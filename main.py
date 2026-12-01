from hashlib import sha256
from pathlib import Path
from time import perf_counter
import csv
from datetime import datetime

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Folder główny z materiałami — skrypt przeszukuje również wszystkie podfoldery.
MATERIALS_FOLDER = Path(
    r"C:\Users\conta\Pictures\studia\Data Science\RAG\Materiały"
)

# Baza jest poza folderem Materiały, więc nie zostanie uznana za dokument.
CHROMA_PATH = r"C:\Users\conta\Pictures\studia\Data Science\RAG\chroma_materialy"

COLLECTION_NAME = "materialy_studia_v1"
EMBEDDING_MODEL = "bge-m3"
CHAT_MODELS = [
    "bielik-v3.1-q4:latest",
    "gemma3:4b",
    "qwen3.5:4b",
    "llama3.2:3b",
    "deepseek-r1:1.5b"
]

print("Wybierz model:")
for index, model_name in enumerate(CHAT_MODELS, start=1):
    print(f"{index}. {model_name}")

choice = input("Numer modelu: ").strip()

if not choice.isdigit() or not 1 <= int(choice) <= len(CHAT_MODELS):
    raise ValueError("Nieprawidłowy wybór modelu.")

CHAT_MODEL = CHAT_MODELS[int(choice) - 1]
print(f"Używam modelu: {CHAT_MODEL}")


def read_txt(path: Path) -> str:
    """Odczytuje TXT w typowych kodowaniach używanych w Windows."""
    for encoding in ("utf-8-sig", "cp1250"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            pass

    return path.read_text(encoding="utf-8", errors="replace")


def load_materials():
    """Wczytuje wszystkie PDF-y i TXT-y z folderu oraz jego podfolderów."""
    files = sorted(
        (
            path
            for path in MATERIALS_FOLDER.rglob("*")
            if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
        ),
        key=lambda path: str(path).lower(),
    )

    if not files:
        raise FileNotFoundError(
            f"Nie znaleziono plików PDF ani TXT w: {MATERIALS_FOLDER}"
        )

    print(f"Znaleziono plików PDF/TXT: {len(files)}")

    documents = []
    failed_files = []

    for number, path in enumerate(files, start=1):
        relative_path = str(path.relative_to(MATERIALS_FOLDER))
        print(f"[{number}/{len(files)}] Wczytuję: {relative_path}", flush=True)

        try:
            if path.suffix.lower() == ".pdf":
                loaded_pages = PyPDFLoader(str(path)).load()

                for page in loaded_pages:
                    if page.page_content and page.page_content.strip():
                        page.metadata["source"] = relative_path
                        documents.append(page)
            else:
                text = read_txt(path).strip()

                if text:
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": relative_path,
                                "file_type": "TXT",
                            },
                        )
                    )
                else:
                    print("  UWAGA: plik TXT jest pusty.")

        except Exception as error:
            failed_files.append((relative_path, str(error)))
            print(f"  BŁĄD odczytu: {error}")

    if not documents:
        raise ValueError("Nie udało się odczytać tekstu z żadnego pliku.")

    if failed_files:
        print(f"\nNie udało się wczytać {len(failed_files)} plików:")
        for filename, error in failed_files:
            print(f"- {filename}: {error}")

    return documents


def make_stable_id(source: str, chunk_number: int) -> str:
    """Tworzy stały identyfikator fragmentu na podstawie pliku i numeru."""
    value = f"{source}::{chunk_number}"
    return sha256(value.encode("utf-8")).hexdigest()


def build_or_update_index(chunks, vector_store):
    """
    Dodaje nowe i zmienione fragmenty, pomija niezmienione
    oraz usuwa fragmenty, których nie ma już w materiałach.
    """
    existing = vector_store.get(include=["metadatas"])
    existing_ids = existing.get("ids", [])
    existing_metadatas = existing.get("metadatas") or []

    existing_by_id = {
        chunk_id: metadata or {}
        for chunk_id, metadata in zip(existing_ids, existing_metadatas)
    }

    expected_ids = set()
    documents_to_add = []
    ids_to_add = []

    for chunk_number, chunk in enumerate(chunks):
        source = chunk.metadata["source"]
        chunk_id = make_stable_id(source, chunk_number)
        content_hash = sha256(chunk.page_content.encode("utf-8")).hexdigest()

        chunk.metadata["content_hash"] = content_hash
        expected_ids.add(chunk_id)

        old_metadata = existing_by_id.get(chunk_id, {})
        if old_metadata.get("content_hash") != content_hash:
            documents_to_add.append(chunk)
            ids_to_add.append(chunk_id)

    if documents_to_add:
        batch_size = 16
        total = len(documents_to_add)

        print(f"\nDodaję lub aktualizuję fragmentów: {total}", flush=True)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)

            print(f"Embeddingi: {end}/{total}", flush=True)

            vector_store.add_documents(
                documents_to_add[start:end],
                ids=ids_to_add[start:end],
            )
    else:
        print("\nNie ma nowych ani zmienionych fragmentów.")

    stale_ids = [
        chunk_id
        for chunk_id in existing_ids
        if chunk_id not in expected_ids
    ]

    if stale_ids:
        vector_store.delete(ids=stale_ids)
        print(f"Usunięto nieaktualnych fragmentów: {len(stale_ids)}")

    unchanged_count = len(chunks) - len(documents_to_add)
    print(f"Fragmentów bez zmian: {unchanged_count}")
    print("Indeks jest gotowy.")


if not MATERIALS_FOLDER.is_dir():
    raise FileNotFoundError(f"Nie znaleziono folderu: {MATERIALS_FOLDER}")


# Wczytanie i podział materiałów
print("Wczytuję materiały...", flush=True)
documents = load_materials()
print(f"Wczytano dokumentów/stron: {len(documents)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
)
chunks = splitter.split_documents(documents)

if not chunks:
    raise ValueError("Nie udało się utworzyć fragmentów tekstu.")

print(f"Utworzono fragmentów: {len(chunks)}")


# Połączenie z trwałą bazą Chroma
print("\nŁączę z bazą wektorową...", flush=True)
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_PATH,
)

build_or_update_index(chunks, vector_store)

# Pobieramy 3 fragmenty, żeby ograniczyć długość kontekstu.
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


# Model generujący odpowiedź
llm_options = {
    "model": CHAT_MODEL,
    "temperature": 0,
    "num_predict": 300,
    "num_ctx": 4096,
    "keep_alive": "10m",
}

if CHAT_MODEL == "qwen3.5:4b":
    llm_options["reasoning"] = False
elif CHAT_MODEL == "deepseek-r1:1.5b":
    llm_options["reasoning"] = False

llm = ChatOllama(**llm_options)


prompt = ChatPromptTemplate.from_template(
    """Odpowiadaj po polsku wyłącznie na zadane pytanie na podstawie podanego kontekstu.
Odpowiedz zwięźle, maksymalnie w 3 zdaniach.
Nie dodawaj informacji spoza kontekstu.
Nie podawaj nazw plików, stron ani źródeł w treści odpowiedzi.
Jeśli kontekst nie zawiera odpowiedzi, napisz:
„Nie znalazłem tej informacji w podanych materiałach”.

Kontekst:
{context}

Pytanie:
{question}

Odpowiedź:
"""
)


def format_docs(docs):
    """Łączy treść znalezionych fragmentów bez etykiet źródeł."""
    return "\n\n".join(doc.page_content for doc in docs)


def format_sources(docs):
    """Zbiera unikalne nazwy plików i stron do wyświetlenia po odpowiedzi."""
    sources = []
    seen = set()

    for doc in docs:
        source = doc.metadata.get("source", "nieznany plik")
        page = doc.metadata.get("page")

        if isinstance(page, int):
            label = f"{source}, strona {page + 1}"
        else:
            label = source

        if label not in seen:
            seen.add(label)
            sources.append(label)

    return "\n".join(f"- {source}" for source in sources)


answer_chain = prompt | llm | StrOutputParser()

results = []

export_path = Path(__file__).parent / (
    f"wyniki_testu_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
)

print("\nMożesz zadawać pytania o wszystkie materiały.")
print("Aby zakończyć, wpisz: koniec")

while True:
    question = input("\nPytanie: ").strip()

    if question.lower() in {"koniec", "exit", "q"}:
        if results:
            with export_path.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "model",
                        "question",
                        "answer",
                        "generation_seconds",
                        "sources",
                    ],
                    delimiter=";",
                )
                writer.writeheader()
                writer.writerows(results)

            print(f"Wyniki zapisano do pliku: {export_path}")
        else:
            print("Nie ma odpowiedzi do zapisania.")

        print("Koniec.")
        break

    if not question:
        continue

    try:
        print("Szukam odpowiednich fragmentów...", flush=True)

        search_start = perf_counter()
        relevant_docs = retriever.invoke(question)
        search_duration = perf_counter() - search_start

        print(f"Wyszukiwanie trwało {search_duration:.1f} s.")

        if not relevant_docs:
            print("Nie znaleziono pasujących fragmentów.")
            continue

        print(
            f"Znaleziono fragmentów: {len(relevant_docs)}. "
            "Generuję odpowiedź:",
            flush=True,
        )

        generation_start = perf_counter()
        answer_parts = []

        for token in answer_chain.stream(
            {
                "context": format_docs(relevant_docs),
                "question": question,
            }
        ):
            answer_parts.append(token)
            print(token, end="", flush=True)

        answer = "".join(answer_parts)
        generation_duration = perf_counter() - generation_start

        results.append(
            {
                "model": CHAT_MODEL,
                "question": question,
                "answer": answer,
                "generation_seconds": round(generation_duration, 1),
                "sources": format_sources(relevant_docs),
            }
        )

        print(f"\n\nGenerowanie trwało {generation_duration:.1f} s.")
        print("\nŹródła:")
        print(format_sources(relevant_docs))
        print()

    except Exception as error:
        print(f"\nWystąpił błąd podczas obsługi pytania: {error}")