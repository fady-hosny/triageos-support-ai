.RECIPEPREFIX = >
.PHONY: all data train eval export verify test clean

all: data train compare eval eda export verify republish

data:
> python3 src/fetch_data.py

train:
> python3 src/train.py

compare:
> python3 src/compare_models.py

eval:
> python3 src/evaluate.py

eda:
> python3 src/eda.py

export:
> python3 src/export_web.py

verify:
> python3 src/verify_export.py

republish:
> python3 src/export_web.py

test:
> python3 -m pytest -q tests

serve:
> python3 -m http.server 8000 --directory web

mlflow-ui:
> mlflow ui --backend-store-uri ./mlruns --port 5000

clean:
> rm -rf artifacts/* reports/figures/*.png data/processed/* mlruns
