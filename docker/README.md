# docker/ — obrazy kontenerów

> Scaffold do rozwijania w Sprintach 4 i 5. Dockerfile i Compose piszą zespoły.

| Plik | Sprint | Kontrakt |
|---|---|---|
| `docker/api.Dockerfile` | S4 | obraz API bez condy; wersje bibliotek modelu jak w treningu; port z `$PORT`; bez sekretów i adresów w obrazie |
| `.dockerignore` (katalog główny) | S4 | do obrazu nie trafiają dane, sekrety ani lokalne artefakty |
| `.env.example` (katalog główny) | S4, uzupełniany w S5 | nazwy zmiennych bez prawdziwych wartości |
| `docker/ui.Dockerfile` | S5 | obraz UI bez zależności ML |
| `docker-compose.yml` (katalog główny) | S5 | usługi `api`, `ui` i `db` (Postgres z nazwanym wolumenem), konfiguracja z `.env`, healthchecki |

Na potrzeby Cloud Run obraz API budujemy jako `linux/amd64` (pre-flight w S5, wdrożenie w S6).

## Sprint 4 — lokalna weryfikacja kontenera API

Po przygotowaniu `docker/api.Dockerfile` można zbudować obraz poleceniem:

```bash
docker build -f docker/api.Dockerfile -t asi-api:s4 .
```

Następnie zespół uruchamia kontener z `PORT`, konfiguracją `API_KEY`, trybem `sql`
i **wolumenem na bazę SQLite**. Ścieżka wolumenu i zmienna `DATABASE_URL` muszą
odpowiadać zaimplementowanej konfiguracji. Do obrazu nie kopiujcie `.env`,
sekretów, pełnych danych ani lokalnych artefaktów nieprzeznaczonych do wdrożenia.

Sprawdźcie wspólnym smoke testem `/healthz`, `/predict`, zapis rekordu i brak
publicznego dostępu do `/predict` bez tokenu. Powtórzcie uruchomienie z limitem
`docker run --memory ...`. Konkretny limit dobierzcie do waszego modelu i zanotujcie
wynik. **Pełny trening i pobieranie W&B nie są częścią smoke testu API.**

Obraz musi umieć wczytać wybrany model ze Sprintu 3, dlatego wersje bibliotek
modelowych muszą być zgodne z pakietem modelu; sam `preflight-s4.txt` nie wystarczy.

## Sprint 5 — wskazówki do Compose (bez gotowego rozwiązania)

Zespół sam przygotowuje `docker-compose.yml`, `docker/ui.Dockerfile` i `.env.example`.
W Compose mają działać usługi `api`, `ui`, `db` (PostgreSQL). Używajcie nazw usług
jako hostów w sieci Compose, a nie `localhost` do komunikacji między kontenerami.

- API: `DATABASE_URL` wskazuje host `db`; obraz API musi instalować sterownik
  `psycopg` z `requirements/preflight-s5.txt` lub równoważnie przypiętą wersję.
- UI: adres API wskazuje usługę `api`; obraz instaluje tylko `ui/requirements.txt`.
- DB: nazwany wolumen i healthcheck gotowości PostgreSQL; ustawienia z env.
- API: healthcheck `/healthz`; zależności startu Compose uwzględniają gotowość DB.
- Sekrety i hasła w lokalnym `.env`, a w repo wyłącznie `.env.example` bez sekretów.

Na lokalnym komputerze zespół uruchamia `docker compose up --build`, następnie
wspólny smoke API (w trybie `sql` z zapisem do PostgreSQL) i manualny UI check.
Po weryfikacji można użyć `docker compose down` (bez `-v`, jeśli dane mają zostać).

W CI referencyjnym sprawdzane są biblioteki UI i PostgreSQL, ale **nie jest
uruchamiany Docker Compose ani prawdziwa baza**. `docker compose config` w CI
jest OPTIONAL zgodnie z wymaganiami Sprintu 5.
