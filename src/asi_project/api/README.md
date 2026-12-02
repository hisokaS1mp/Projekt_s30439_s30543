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

## Uruchomienie lokalne

Uruchom z katalogu głównego repozytorium, w środowisku `asi-ml`:

```bash
python -m pip install -r requirements/preflight-s3.txt -r requirements/api.txt -c constraints.txt
python -m pip install --no-deps -e .
```

Skopiuj `.env.example` do `.env` i ustaw własny `API_KEY`. Dostęp do modelu produkcyjnego
w W&B wymaga `wandb login` lub ustawienia `WANDB_API_KEY`. Następnie uruchom:

```bash
python -m uvicorn asi_project.api.main:app
```

W żądaniu do `/predict` przekaż klucz w nagłówku `X-API-Key`. Schemat żądania jest w `/docs`.
