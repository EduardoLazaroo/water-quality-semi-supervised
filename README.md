# Aprendizado semissupervisionado para classificação da potabilidade da água

**Atividade 2 — Mineração de Dados**  
**UNESP — Mestrado**  
**Autores:** Eduardo Lázaro e Bruno Pavan  
**Professora:** Veronica  

Este projeto avalia duas técnicas de aprendizado semissupervisionado no dataset
Water Potability: Self-Training e Label Spreading. A Regressão Logística,
treinada somente com os rótulos disponíveis, é o baseline.

## Pergunta de pesquisa

> Como a quantidade de exemplos rotulados influencia o desempenho de técnicas
> semissupervisionadas na classificação da potabilidade da água?

## Resumo dos resultados

- O Label Spreading obteve o maior Macro-F1 nos quatro cenários avaliados. O
  maior valor foi **0,5149 ± 0,0117**, com 20% dos dados de treino rotulados.
- O dataset é desbalanceado (aproximadamente 61% da classe 0 e 39% da classe
  1). Por isso, Macro-F1 e acurácia balanceada são as métricas principais.
- O Self-Training não apresentou ganho consistente em relação ao baseline e,
  com poucos rótulos, aceitou muitos pseudorrótulos.

| Modelo | Rótulos | Macro-F1 | Acurácia balanceada |
|---|---:|---:|---:|
| Baseline | 5% | 0,4681 ± 0,0315 | 0,5097 ± 0,0223 |
| Baseline | 20% | 0,4214 ± 0,0267 | 0,5119 ± 0,0104 |
| Self-Training | 5% | 0,4615 ± 0,0169 | 0,5042 ± 0,0151 |
| Self-Training | 20% | 0,4081 ± 0,0178 | 0,5069 ± 0,0053 |
| Label Spreading | 5% | 0,4833 ± 0,0246 | 0,5047 ± 0,0188 |
| Label Spreading | 20% | **0,5149 ± 0,0117** | **0,5370 ± 0,0100** |

Os resultados completos estão em
[results/experimental_summary_metrics.csv](results/experimental_summary_metrics.csv).

## Organização

```text
data/
  water_potability.csv                 Dataset usado no estudo
figures/
  *.png                                Gráficos gerados pelo experimento
results/
  experimental_runs_detailed.csv       As 60 execuções individuais
  experimental_summary_metrics.csv     Médias e desvios por método
  paired_macro_f1_comparisons.csv      Comparações pareadas com o baseline
src/
  data_loader.py                       Leitura e validação do dataset
  preprocessing.py                     Separação e pré-processamento
  models.py                            Modelos avaliados
  experiment.py                        Execução e cálculo das métricas
  statistical_analysis.py              Comparações pareadas
  visualization.py                     Gráficos
run_experiments.py                     Script principal
experimento_agua_semissupervisionado.ipynb
relatorio_tecnico.md
relatorio_tecnico.pdf
requirements.txt
```

## Reprodução

O projeto foi executado com Python 3.13. Crie um ambiente virtual e instale as
dependências:

```bash
python -m pip install -r requirements.txt
```

Para executar as 60 avaliações e atualizar os resultados:

```bash
python run_experiments.py
```

Para executar o notebook:

```bash
python -m nbconvert --to notebook --execute --inplace experimento_agua_semissupervisionado.ipynb
```

Para gerar o relatório em PDF:

```bash
python generate_pdf_report.py
```

## Protocolo experimental

- Divisão estratificada de 80% para treino e 20% para teste.
- Imputação por mediana e padronização ajustadas somente no treino.
- Quatro proporções de rótulos no treino: 5%, 10%, 20% e 40%.
- Cinco sementes por cenário: 42, 101, 202, 303 e 404.
- Os três métodos usam exatamente os mesmos exemplos rotulados em cada
  repetição.
- O conjunto de teste não participa da imputação, padronização, treinamento,
  propagação de rótulos ou escolha de pseudorrótulos.
