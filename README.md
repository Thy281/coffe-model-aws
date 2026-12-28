# Coffee Model AWS

Projeto de machine learning para estimar **horas de sono (`Sleep_Hours`)** a partir de consumo de café, características pessoais e hábitos. Compara Ridge, Random Forest e XGBoost com Grid Search e Optuna (TPE), usando uma baseline Dummy. Os experimentos são registrados no MLflow, e as camadas de dados podem ser enviadas ao Amazon S3.

## Fluxo do projeto

```text
Bronze (CSV) → Limpeza → Silver (Parquet) → ABT Gold (Parquet)
                                              ↓
                                    Treino 80% / Teste 20%
                                              ↓
                               Pipeline + Grid / Optuna + CV
                                              ↓
                                    MLflow → Avaliação → Gráficos
```

- **Bronze:** dados originais em `data/bronze/coffe.csv`.
- **Silver:** remoção de duplicados, registros com valores ausentes e colunas `ID` e `Sleep_Quality`.
- **Gold:** tabela analítica com 13 features e a target, separada das entradas no treinamento.
- **Pré-processamento:** StandardScaler nas variáveis numéricas e OneHotEncoder nas categóricas, dentro da pipeline validada por CV.
- **Treinamento:** Grid e Optuna usam as mesmas opções de hiperparâmetros e cinco folds apenas nos 80% de treino. O menor MAE médio escolhe a configuração de cada modelo; o refit usa todo o treino. O Dummy prevê a mediana aprendida no treino e passa pelos mesmos folds, sem busca de parâmetros.
- **Avaliação:** MAE, RMSE e R² nos 20% reservados, sem ajustar o modelo nesse conjunto.

## Grid Search versus Optuna

O Grid Search avalia todas as combinações da grade. O Optuna usa o sampler TPE para escolher novas configurações com base nos resultados anteriores, após as tentativas iniciais aleatórias. Ele não garante avaliar todas as opções nem encontrar o mesmo resultado do Grid.

No código atual, cada modelo tem versões `_Grid` e `_Optuna`. O Optuna recebe 20 tentativas por modelo; os valores permitidos são os mesmos do Grid. O Dummy tem uma única configuração. Com cinco folds:

| Modelo | Configurações no Grid | Tentativas no Optuna | Ajustes nos folds: Grid / Optuna |
| --- | ---: | ---: | ---: |
| Ridge | 4 | 20 | 20 / 100 |
| Random Forest | 27 | 20 | 135 / 100 |
| XGBoost | 45 | 20 | 225 / 100 |

Cada busca também faz um ajuste final com todo o treino. As tentativas do Optuna podem repetir combinações: 20 tentativas não significam 20 configurações diferentes. Os orçamentos são distintos, portanto a comparação representa o custo das buscas configuradas, não uma vantagem universal de um algoritmo.

### Resultados da validação cruzada

Valores da rodada mostrada no MLflow, sem `Sleep_Quality`. Cada par Grid/Optuna apresentou as mesmas métricas na precisão exibida:

| Modelo | MAE CV (h) ↓ | RMSE CV (h) ↓ | R² CV ↑ | Grid: busca + refit (s) | Optuna: busca + refit (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | 0,564073 | 0,738190 | 0,637105 | 0,20 | 1,06 |
| Random Forest | 0,566597 | 0,735682 | 0,639560 | 395,08 | 274,65 |
| XGBoost | **0,562773** | **0,732530** | **0,642652** | 50,78 | 13,15 |
| Dummy (mediana) | 0,982788 | 1,226853 | -0,002361 | 0,07 | — |

A métrica `search_refit_seconds` mede busca e treinamento final; a coluna Duration do MLflow inclui também avaliação e salvamento de artefatos. Nesta rodada, o Optuna reduziu esse tempo em aproximadamente **30% no Random Forest** e **74% no XGBoost**, com as mesmas métricas de CV. No Ridge, o Grid foi mais rápido, pois há apenas quatro opções. Métricas iguais não comprovam que os hiperparâmetros escolhidos sejam iguais.

O XGBoost reduziu o MAE de CV em aproximadamente **43%** frente ao Dummy. A diferença entre XGBoost e Ridge é de cerca de cinco segundos de MAE; médias isoladas não comprovam superioridade estatística. Compare também dispersão entre folds e custo de execução. Uma única rodada não garante a mesma economia com outras sementes ou espaços de busca.

## Resultados antigos, atuais e vazamento de dados

A rodada histórica usava `Sleep_Quality`, além das outras entradas, para prever `Sleep_Hours`. A versão atual remove essa coluna na limpeza, na construção da ABT e na seleção das features do modelo.

**Vazamento de dados** ocorre quando o treinamento usa informação que não estaria legitimamente disponível na previsão, como uma variável calculada a partir da resposta ou informação do teste utilizada para ajustar o modelo. Isso pode gerar métricas otimistas que não se sustentam no uso real.

No caso de `Sleep_Quality`, existe risco se ela for derivada de `Sleep_Hours` ou só estiver disponível após o período de sono que se pretende prever. A presença de uma variável relacionada ao sono, por si só, não comprova vazamento: faltam confirmar sua origem e o momento de disponibilidade. A remoção é uma precaução; a queda das métricas não prova que houve vazamento.

### Comparação histórica no teste

A tabela abaixo reproduz a comparação de teste apresentada, com MAE arredondado em minutos. Ela compara rodadas com features e estratégias de busca diferentes; não isola o efeito do Optuna nem o da retirada da coluna.

| Modelo | MAE antigo com `Sleep_Quality` (min) ↓ | MAE atual sem a coluna (min) ↓ | R² antigo → atual |
| --- | ---: | ---: | ---: |
| Ridge | 23,88 | 33,85 | 0,835 → 0,630 |
| Random Forest | 24,21 | 34,02 | 0,835 → 0,630 |
| XGBoost | 23,94 | 33,79 | 0,838 → 0,633 |
| Dummy | — | 57,72 | — → -0,0003 |

Mesmo com erros maiores que os históricos, o XGBoost atual reduziu o MAE de teste em aproximadamente **41,5%** frente ao Dummy. Os resultados de CV e teste são avaliações distintas e não devem ser apresentados como se fossem do mesmo conjunto.

A comparação atual Grid/Optuna usa as mesmas features e apresentou métricas de CV equivalentes, portanto não sustenta atribuir a piora histórica somente ao Optuna. Para investigar a contribuição de uma feature, seria necessário um experimento controlado na validação, mantendo dados, folds e configuração comparáveis.

O pré-processamento é ajustado dentro de cada fold, e o teste não participa de `fit` ou da busca. Contudo, consultar repetidamente suas métricas para escolher modelos ou alterar hiperparâmetros também compromete sua independência. Use a validação para decisões e o teste para reportar o resultado final.

O notebook dos modelos e os gráficos foram atualizados para as sete execuções atuais, sem `Sleep_Quality`. A EDA exploratória continua descrevendo a Bronze original; confira os IDs fixos antes de comparar com novas rodadas. Veja o [notebook dos modelos](nootbook/eda/view_models.ipynb) e o [notebook exploratório](nootbook/eda/view_eda.ipynb).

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

O MLflow registra sete execuções: Ridge, Random Forest e XGBoost nas versões `_Grid` e `_Optuna`, mais `Dummy`. São salvos parâmetros, métricas `cv_*` e `test_*`, tempo `search_refit_seconds`, quantidade `n_candidates`, pipelines treinadas e a tabela `previsoes_teste.json`. Para Optuna, o histórico fica em `optuna/trials.json`. A avaliação busca a execução concluída mais recente de cada nome; preserve a mesma Gold e a divisão dos dados entre treino e avaliação, pois execuções mais recentes podem pertencer a rodadas diferentes.

### 5. Explorar os resultados

```bash
python nootbook/02_exploration.py
jupyter lab
```

Selecione o kernel da `.venv` para executar os notebooks. Os gráficos são salvos em `reports/figures/models/`.

**A análise dos modelos aponta para IDs fixos das sete execuções atuais, com saídas salvas no notebook.** Para analisar novos treinamentos, atualize o dicionário `RUNS` em [02_exploration.py](nootbook/02_exploration.py). O script lê os registros locais do MLflow quando disponíveis; caso contrário, consulta o servidor.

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

Os resultados representam associações, não demonstram que café causa alterações no sono. `Sleep_Quality` foi retirada do fluxo atual por risco de vazamento; sua origem e disponibilidade ainda precisam ser verificadas para concluir se as métricas históricas estavam contaminadas. A origem e a licença do dataset também precisam ser documentadas. A divisão aleatória e as métricas destas rodadas não garantem desempenho em outra população ou período.
