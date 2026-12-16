# api/ — usługa predykcji

Pliki usługi w Sprincie 4:

| Plik | Rola i kontrakt |
|---|---|
| `main.py` | `/healthz` (status, wersja modelu, tryb persistence) i `/predict` (etykieta, prawdopodobieństwo klasy pozytywnej, wersja modelu); model wczytywany raz; input normalization na wejściu |
| `schemas.py` | schematy Pydantic żądania i odpowiedzi |
| `settings.py` | konfiguracja z env (pydantic-settings z `env_file`) i prosty token dostępu do usługi `API_KEY` |
| `repository.py` | persistence z trybami `sql` i `disabled`; zapis rekordu predykcji |

Kolejne sprinty: S5 — ten sam kod z Postgresem w compose; S6 — `API_KEY` z Secret Managera
i jawny tryb `disabled` w Cloud Run bez zewnętrznej bazy. Testy API: `tests/api/`.

## Pre-flight i uruchomienie lokalne

Uruchom z katalogu głównego repozytorium, w środowisku `asi-ml`:

```bash
python -m pip install -r requirements/preflight-s3.txt -r requirements/preflight-s4.txt -c constraints.txt
python -m pip install --no-deps -e .
python -m pip check
```

Plik `preflight-s4.txt` zawiera FastAPI, Uvicorn, SQLAlchemy, `pydantic-settings`
i HTTPX do testów. `preflight-s3.txt` dostarcza W&B i AutoGluon do obsługi modelu.
Zależności potrzebne do wczytania konkretnego modelu muszą być zgodne z jego
`metadata.json` i uwzględnione również w obrazie Dockera.

Skopiuj `.env.example` do `.env`, ustaw `API_KEY` i sprawdź, czy `WANDB_ENTITY`
wskazuje na zespół z modelem produkcyjnym. Dostęp do modelu wymaga `wandb login`
lub ustawienia `WANDB_API_KEY`. Następnie uruchom:

```bash
python -m uvicorn asi_project.api.main:app --port "${PORT:-8000}"
```

W żądaniu do `/predict` przekaż klucz w nagłówku `X-API-Key`. Schemat żądania jest w `/docs`.

## Minimalny zakres weryfikacji

- `/healthz`: działa bez tokenu; zawiera status, wersję modelu, tryb persistence.
- `/predict`: poprawny token, odpowiedź z etykietą, probability i wersją modelu;
  błędne dane → 422, brak/zły token → 401.
- Model ładowany raz, a normalizacja wejścia wykonywana przed inferencją.
- `sql`: poprawna predykcja zapisuje rekord przez repository do SQLite.
- `disabled`: identyczna predykcja nie tworzy zapisu.
- Log: jedna linia JSON na predykcję bez ujawniania sekretów.
- Przed demo: smoke test prawdziwego modelu w kontenerze według
  [instrukcji Sprintu 4](../../../docs/sprints/SPRINT_4.md#jak-sprawdzić-że-sprint-4-jest-gotowy).

W CI testujemy logikę API bez W&B online, bez treningu AutoGluona i bez
prawdziwego artefaktu. Nie zastępuje to lokalnego smoke testu produkcyjnego modelu.
