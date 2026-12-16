# ADR-3: Sposób dostarczania modelu produkcyjnego do kontenera API i dobór limitu pamięci

- **Status:** proponowany
- **Sprint:** S4
- **Autor:** Wiktoria Wydra
- **Recenzent:** Oleksandra Sarry

## Kontekst

Usługa API (`asi-api:s4`) uruchamiana w kontenerze Docker musi wczytać produkcyjny pakiet modelu AutoGluon (`online-shoppers-model:production`, wersja `v0`) wybrany w ADR-2 i obsługiwać żądania `/predict` w ograniczonym budżecie pamięci (docelowo także w Cloud Run w Sprincie 6). Do obrazu nie wolno pakować sekretów ani pełnych danych, a kontrakt Sprintu 4 wymaga jednokrotnego ładowania modelu w cyklu życia aplikacji i weryfikacji działania z limitem `--memory`.

## Rozważone opcje

1. **Pobieranie artefaktu `:production` z W&B raz przy starcie kontenera (`lifespan`)** — obraz zawiera wyłącznie kod aplikacji i przypięte biblioteki (`preflight-s3.txt`, `preflight-s4.txt`), a model jest pobierany do katalogu tymczasowego podczas uruchomienia aplikacji i trzymany w pamięci do jej zamknięcia.
2. **Wbudowanie pakietu modelu bezpośrednio w obraz Dockera (`COPY`)** — artefakt jest pobierany w trakcie `docker build` i zapisywany w warstwie obrazu.
3. **Pobieranie artefaktu z Google Cloud Storage (GCS) lub montowanie z lokalnej ścieżki (`MODEL_PATH`)** — odcięcie runtime'u od W&B poprzez dodatkową konfigurację w `Settings` i infrastrukturę obiektową.

## Decyzja

Wybieramy **opcję 1: jednokrotne pobieranie artefaktu `online-shoppers-model:production` z W&B w `lifespan` przy starcie kontenera** oraz limit pamięci **`1 GiB`** (`--memory=1g`) dla uruchomienia lokalnego.

Takie rozwiązanie zachowuje czysty, mniejszy obraz bez artefaktów binarnych i pozwala podmienić model przez zmianę aliasu `:production` w W&B i restart kontenera bez przebudowy obrazu. Pomiary z lokalnego kontenera potwierdzają, że limit `1 GiB` zapewnia bezpieczny zapas pamięci zarówno podczas ładowania modelu, jak i po inferencji:

| Wielkość | Wartość | Skąd pochodzi |
|---|---|---|
| Rozmiar artefaktu `online-shoppers-model:v0` | 213,77 MiB | ADR-2 (publikacja w W&B; `NET I/O` kontenera przy starcie: 227 MB) |
| Zużycie RAM kontenera po starcie i wczytaniu modelu | 359,6 MiB (35,12% z 1 GiB) | `docker stats --no-stream asi-api` przy `--memory=1g` |
| Zużycie RAM kontenera po pierwszym `/predict` | 253,7 MiB (24,78% z 1 GiB) | `docker stats --no-stream asi-api` po `scripts/smoke_api.py` |
| Latencja pierwszej predykcji w kontenerze | 743,39 ms | Strukturalny log JSON z `docker logs asi-api` |

## Odrzucone alternatywy

- **Wbudowanie modelu w warstwę obrazu (opcja 2):** powiększa obraz o ponad 213 MiB i wymusza przebudowanie oraz ponowny push całego obrazu przy każdej promocji nowej wersji modelu.
- **Pobieranie z GCS / obsługa lokalnego `MODEL_PATH` już w S4 (opcja 3):** w Sprincie 4 infrastruktura GCP nie jest jeszcze skonfigurowana, a dodawanie alternatywnego źródła w `Settings` zwiększyłoby złożoność przed wdrożeniem Docker Compose (S5). Opcja pozostaje otwarta jako osobna zmiana w S5/S6.
- **Pobieranie modelu przy każdym żądaniu `/predict`:** odrzucone od razu — transfer ~227 MB i ponowna deserializacja AutoGluona uniemożliwiłyby responsywne działanie API.

## Konsekwencje

- **Co ułatwia:** aktualizacja modelu sprowadza się do przepięcia aliasu `:production` w W&B i restartu kontenera; obraz `asi-api` nie przechowuje danych binarnych ani kluczy W&B.
- **Co utrudnia:** wydłuża czas startu kontenera (*cold start*, pobieranie ~214 MiB z W&B) oraz wymaga dostępności W&B i przekazania `WANDB_API_KEY` w środowisku uruchomieniowym (w tym jako sekretu w Secret Managerze w S6).
- **Kolejne sprinty (S5–S6):** przy wdrożeniu na Cloud Run należy uwzględnić czas *cold startu* (timeout startowy / startup probe), limit pamięci co najmniej `1 GiB` oraz rozważyć opcjonalny `MODEL_PATH` lub migrację artefaktu do GCS, jeśli wymagany będzie start bez zależności od zewnętrznego W&B.

## Historia

| Data | Zmiana |
|---|---|
| 2026-12-16 | utworzenie szkicu ADR-3 na podstawie pomiarów kontenera `asi-api:s4` |
