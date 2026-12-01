# RAG — analiza materiałów

Aplikacja w języku Python korzysta z lokalnych modeli Ollama, aby:

- wczytywać pliki PDF i TXT z wskazanego folderu,
- tworzyć lokalną bazę wektorową Chroma,
- wyszukiwać fragmenty pasujące do pytania,
- generować krótką odpowiedź po polsku na podstawie materiałów,
- wyświetlać nazwy plików i strony użyte jako źródła.

## Wymagania

Przed uruchomieniem zainstaluj:

- Windows 10 lub Windows 11,
- Python 3.11 lub nowszy,
- Git,
- Ollamę,
- co najmniej jeden model czatu dostępny w Ollamie,
- model embeddingów `bge-m3`,
- folder zawierający pliki PDF i/lub TXT.

## 1. Pobierz repozytorium

Otwórz terminal PowerShell i wykonaj:

```bash
git clone https://github.com/kingaosiewicz/rag-llm-model-comparison.git
cd rag-llm-model-comparison
```

Jeżeli projekt został pobrany jako archiwum ZIP, rozpakuj go i otwórz terminal w folderze zawierającym plik `main.py`.

## 2. Zainstaluj Pythona

Pobierz Pythona ze strony:

https://www.python.org/downloads/

Podczas instalacji zaznacz opcję:

```text
Add python.exe to PATH
```

Sprawdź instalację:

```bash
python --version
```

## 3. Zainstaluj Ollamę

Pobierz Ollamę ze strony:

https://ollama.com/download

Po instalacji uruchom Ollamę i sprawdź, czy działa:

```bash
ollama --version
```

Jeżeli Ollama działa poprawnie, sprawdzenie zainstalowanych modeli:

```bash
ollama list
```

Na tym etapie lista może być pusta. Nie zamykaj aplikacji Ollama działającej w tle.

## 4. Pobierz model embeddingów

Model embeddingów `bge-m3` jest wymagany, aby program indeksował i wyszukiwał tekst:

```bash
ollama pull bge-m3
```

Sprawdzenie:

```bash
ollama list
```

Po pobraniu na liście powinien być widoczny model `bge-m3`.

## 5. Pobierz modele czatu dostępne przez `ollama pull`

W `main.py` znajdują się domyślnie następujące modele czatu dostępne do pobrania poleceniami Ollama:

```powershell
ollama pull gemma3:4b
ollama pull qwen3.5:4b
ollama pull llama3.2:3b
```

Nie musisz pobierać wszystkich modeli. Wystarczy pobrać co najmniej jeden model czatu oraz model embeddingów `bge-m3`.

Jeśli pobierzesz inny wariant lub tag modelu, sprawdź jego dokładną nazwę w `ollama list` i zaktualizuj odpowiedni wpis w liście `CHAT_MODELS` w `main.py`. Szczegóły znajdują się w sekcji „Dopasuj nazwy modeli w programie”.

Nie musisz pobierać wszystkich modeli. Wystarczy pobrać co najmniej jeden model czatu oraz model embeddingów `bge-m3`.

## 6. Pobierz i skonfiguruj Bielika

W tej wersji projektu lista `CHAT_MODELS` zawiera domyślnie `bielik-v3.1-q4:latest`, ale możesz użyć Bielika v3.2 albo nowszej wersji, o ile pobrany plik GGUF jest obsługiwany przez Ollamę.

W projekcie wykorzystano model:

```text
Bielik 11B v3.1 Instruct GGUF
```

Pobierz wariant w formacie GGUF i wykonaj instrukcję importu do Ollamy dostępną przy tym modelu.

1. Otwórz https://www.bielik.ai/models i wybierz potrzebny model Bielik Instruct w formacie GGUF.
2. Pobierz wariant Q4 lub inną kwantyzację odpowiednią dla swojego komputera.
3. Pobierz plik `.gguf` i skopiuj go do folderu projektu, obok `main.py`.
4. W folderze projektu utwórz plik o nazwie `Modelfile`. W PowerShell możesz otworzyć Notatnik poleceniem:

   ```powershell
   notepad Modelfile
   ```

5. Wpisz do `Modelfile` ścieżkę z dokładną nazwą pobranego pliku:

   ```text
   FROM ./NAZWA_POBRANEGO_PLIKU.gguf
   ```

   Zastąp `NAZWA_POBRANEGO_PLIKU.gguf` rzeczywistą nazwą pobranego pliku. Zapisz plik i zamknij Notatnik.

6. Zaimportuj model do Ollamy i nadaj mu lokalną nazwę. Przykład dla Bielika v3.1:

   ```powershell
   ollama create bielik-v3.1-q4:latest -f Modelfile
   ```

7. Sprawdź lokalne nazwy modeli:

   ```powershell
   ollama list
   ```

Nazwa podana po `ollama create` jest nazwą lokalnego modelu w Ollamie. Musi być dokładnie taka sama jak wpis w `CHAT_MODELS` w `main.py`.

W `main.py` program oczekuje nazwy:

```text
bielik-v3.1-q4:latest
```

Jeżeli masz inną nazwę, możesz ją zmienić w tej części pliku `main.py`:

```python
CHAT_MODELS = [
    "bielik-v3.1-q4:latest",
    "gemma3:4b",
    "qwen3.5:4b",
    "llama3.2:3b",
]
```

Przykład:

```python
CHAT_MODELS = [
    "moja-nazwa-bielika",
    "gemma3:4b",
    "qwen3.5:4b",
    "llama3.2:3b",
]
```

Nie pobieraj innych wersji Bielika do programu, jeżeli nie zmienisz tej nazwy w `CHAT_MODELS`. Nazwa `bielik-v3.1-q4:latest` odwołuje się do importowanego wariantu Q4.

Nazwa modelu `Bielik 11B v3.2 Instruct GGUF` nie jest listowana jako publicznie dostępna w aktualnym katalogu modelowym — użyj dostępnego wariantu `Bielik 11B v3.1 Instruct GGUF`, jeżeli jest to model, który chcesz wykorzystać.

## 7. Dopasuj nazwy modeli w programie

Przed uruchomieniem sprawdź lokalne nazwy modeli:

```powershell
ollama list
```

Otwórz `main.py` i sprawdź listę `CHAT_MODELS`:

```python
CHAT_MODELS = [
    "bielik-v3.1-q4:latest",
    "gemma3:4b",
    "qwen3.5:4b",
    "llama3.2:3b",
]
```

Każdy wpis dostępny w menu programu musi dokładnie odpowiadać nazwie modelu wyświetlonej przez `ollama list`, łącznie z tagiem po dwukropku.

Na przykład, jeśli zaimportujesz Bielika v3.2 jako `bielik-v3.2:latest`, zmień pierwszy wpis na:

```python
CHAT_MODELS = [
    "bielik-v3.2:latest",
    "gemma3:4b",
    "qwen3.5:4b",
    "llama3.2:3b",
]
```

Jeśli pobierzesz inną wersję lub wariant Gemmy, Qwena lub Llamy, zaktualizuj odpowiedni wpis w tej samej liście.

Możesz usunąć z listy modele, których nie pobrałeś. Nie należy natomiast wybierać nazwy modelu, którego nie ma w `ollama list`, ponieważ spowoduje to błąd.

## 8. Utwórz środowisko wirtualne i zainstaluj zależności

W folderze projektu wykonaj:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 9. Przygotuj materiały

Przygotuj folder zawierający pliki PDF i/lub TXT. Program przeszukuje również podfoldery tego folderu.

Przykładowa ścieżka:

```text
C:\Moje dokumenty\Materiały
```

## 10. Uruchom program

Upewnij się, że Ollama działa, a następnie uruchom w aktywnym środowisku wirtualnym:

```powershell
python main.py
```

Wpisz ścieżkę do folderu z materiałami i wybierz z menu wcześniej pobrany model czatu.

Model embeddingów `bge-m3` jest używany niezależnie od wybranego modelu czatu.

Wpisz `koniec`, `exit` albo `q`, aby zakończyć program.

## Lokalna baza Chroma

Przy pierwszym uruchomieniu program automatycznie utworzy obok `main.py` folder:

```text
chroma_materialy/
```

## Rozwiązywanie problemów

### Wybrany model nie został znaleziony

Sprawdź lokalne nazwy:

```powershell
ollama list
```

Upewnij się, że nazwa wybranego modelu z menu programu dokładnie odpowiada nazwie z tej listy. W razie potrzeby popraw listę `CHAT_MODELS` w `main.py`.

### Nie znaleziono folderu z materiałami

Sprawdź ścieżkę i upewnij się, że folder zawiera przynajmniej jeden plik TXT lub plik PDF z warstwą tekstową (OCR)

### Brakuje bibliotek Pythona

Aktywuj środowisko wirtualne i ponownie wykonaj:

```powershell
pip install -r requirements.txt
```
