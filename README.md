# Coffee Model AWS

Projeto de machine learning para estimar **horas de sono (`Sleep_Hours`)** a partir de consumo de café, características pessoais e hábitos. Compara Ridge, Random Forest e XGBoost, com rastreamento de experimentos no MLflow e envio das camadas de dados ao Amazon S3.

## Fluxo do projeto

```text
Bronze (CSV) → Limpeza → Silver (Parquet) → ABT Gold (Parquet)
                                              ↓
                                    Treino 80% / Teste 20%
                                              ↓
                               Pré-processamento + GridSearchCV
                                              ↓
                                    MLflow → Avaliação → Gráficos
```

- **Bronze:** dados originais em `data/bronze/coffe.csv`.
- **Silver:** remoção de duplicados, registros com valores ausentes e coluna `ID`.
- **Gold:** tabela analítica com 14 features e a target, separada das entradas no treinamento.
- **Pré-processamento:** StandardScaler nas variáveis numéricas e OneHotEncoder nas categóricas, dentro da pipeline validada por CV.
- **Treinamento:** busca de hiperparâmetros com cinco folds apenas nos 80% de treino. O menor MAE médio escolhe a configuração de cada modelo; o refit usa todo o treino.
- **Avaliação:** MAE, RMSE e R² nos 20% reservados, sem ajustar o modelo nesse conjunto.

## Resultados

Rodada registrada com 10.000 registros: 8.000 para treino e 2.000 para teste.

| Modelo | MAE de teste (horas) ↓ | RMSE de teste (horas) ↓ | R² de teste ↑ |
| --- | ---: | ---: | ---: |
| Ridge | **0,397980** | 0,489118 | 0,835478 |
| Random Forest | 0,403530 | 0,490048 | 0,834852 |
| XGBoost | 0,399065 | **0,485998** | **0,837570** |

Ridge apresentou o menor MAE, aproximadamente **23,9 minutos**. XGBoost obteve o menor RMSE e o maior R². A diferença de MAE entre eles é de cerca de quatro segundos; esses resultados isolados não comprovam superioridade estatística.

![Comparação de MAE, RMSE e R² na validação e no teste](reports/figures/models/01_metricas_cv_teste.png)

Veja a análise com previsões, resíduos e erros por faixa de sono no [notebook dos modelos](nootbook/eda/view_models.ipynb). A análise inicial dos dados está no [notebook exploratório](nootbook/eda/view_eda.ipynb).

## Estrutura

```text
data/
├── bronze/coffe.csv
├── silver/coffe.parquet
└── gold/ABT.parquet
src/
├── cleaning/etl.py
├── features/build_abt.py
├── modeling/
│   ├── pipeline/
│   └── train.py
└── evaluation/
    ├── evaluate.py
    └── run_evaluate.py
nootbook/
├── aws_data.py
├── 01_exploration.py
├── 02_exploration.py
└── eda/
reports/figures/
requirements.txt
```

## Como executar

Use **Python 3.11** e execute os comandos na raiz do repositório.

### 1. Ambiente

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Disponibilize o dataset original em `data/bronze/coffe.csv`. A origem e a licença do dataset ainda precisam ser documentadas.

### 2. Preparar os dados

```bash
python -m src.cleaning.etl
python -m src.features.build_abt
```

### 3. Iniciar o MLflow

Em um terminal separado, com o ambiente ativado:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --serve-artifacts --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

A interface estará em [localhost:5000](http://127.0.0.1:5000). O treinamento utiliza o experimento `CoffeeAWS`.

### 4. Treinar e avaliar

```bash
python -m src.modeling.train
python -m src.evaluation.run_evaluate
```

O MLflow registra parâmetros, métricas de validação, pipelines treinadas e a tabela `previsoes_teste.json`, com valores reais, previsões e erros absolutos. A avaliação busca o treinamento concluído mais recente de cada modelo. Preserve a mesma Gold e a divisão dos dados entre treino e avaliação.

### 5. Explorar os resultados

```bash
python nootbook/02_exploration.py
jupyter lab
```

Selecione o kernel da `.venv` para executar os notebooks. Os gráficos são salvos em `reports/figures/models/`.

**A análise dos modelos aponta para IDs fixos da rodada apresentada acima.** Para analisar novos treinamentos, atualize o dicionário `RUNS` em [02_exploration.py](nootbook/02_exploration.py). O script lê os registros locais do MLflow quando disponíveis; caso contrário, consulta o servidor.

## Amazon S3

O envio usa o bucket padrão `coffe-bucket-s3`, região **us-east-1 (Norte da Virgínia)** e perfil AWS `coffe-model-aws`.

```bash
aws configure --profile coffe-model-aws
python nootbook/aws_data.py
```

O bucket deve existir, e o perfil deve ter permissão `s3:PutObject` nos prefixos `bronze/`, `silver/` e `gold/`. Para leitura pelo S3, também é necessário `s3:GetObject`.

Cada camada envia os arquivos locais ao respectivo prefixo. Pastas vazias não enviam arquivos. Executar novamente reenvia os arquivos para as mesmas chaves; não há detecção de alterações nem exclusão de objetos remotos. Esse script não executa as transformações entre camadas. O treinamento atual lê a Gold local.

É possível personalizar `AWS_PROFILE` e `S3_BUCKET` por variáveis de ambiente. Mantenha as credenciais fora do código e do Git.

### Consulta das camadas com Amazon Athena

Além do armazenamento no S3, as camadas estão disponíveis para consulta SQL no Athena. Na captura abaixo, a fonte de dados é `AwsDataCatalog`, o banco é `db-coffee` e aparecem as tabelas `coffee_bronze`, `coffee_silver` e `coffee_gold`.

O S3 armazena os arquivos; o catálogo mantém os metadados das tabelas; o Athena permite consultá-las com SQL. Essa consulta é uma etapa de exploração e conferência dos dados, separada do treinamento local dos modelos.

No banco `db-coffee`, foi executada a consulta:

```sql
SELECT * FROM coffee_gold LIMIT 10;
```

A execução foi concluída e retornou 10 registros da Gold, incluindo colunas como `age`, `country`, `coffee_intake`, `caffeine_mg` e `bmi`. A captura informa **595 ms de execução** e **112,19 KB de dados verificados** para essa consulta específica; esses números não são uma estimativa para outras consultas.

![Consulta da camada Gold concluída no Amazon Athena](reports/figures/aws/athena_gold.png)

A captura comprova a consulta à tabela Gold, mas não mostra como as tabelas foram criadas nem suas localizações no S3. O script [aws_data.py](nootbook/aws_data.py) faz os uploads; não cria o catálogo ou executa consultas no Athena.

## Limites da análise

Os resultados representam associações, não demonstram que café causa alterações no sono. A feature `Sleep_Quality` exige verificar se estaria disponível no momento da previsão e se não deriva da target. A divisão aleatória e as métricas desta rodada não garantem desempenho em outra população ou período.
