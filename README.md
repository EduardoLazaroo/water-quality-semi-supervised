# Aprendizado semissupervisionado na classificação da potabilidade da água

Comparação entre **Self-Training**, **Label Spreading** e um baseline supervisionado de **Regressão Logística** para prever a potabilidade da água quando apenas uma fração dos exemplos tem rótulo.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-semi--supervised-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Testes](https://img.shields.io/badge/testes-unittest-blue)](tests/)
[![Licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green)](LICENSE)

> Contexto: Atividade 2 (Aprendizado Semissupervisionado) da disciplina de Mineração de Dados do mestrado na UNESP, desenvolvida em novembro de 2026 por Eduardo Lázaro e Bruno Pavan.

## Sobre

Rotular amostras de água exige análise laboratorial, então é comum ter muitos registros sem rótulo. O projeto mede quanto métodos semissupervisionados conseguem aproveitar esses registros no dataset *Water Potability* (3.276 amostras, 9 atributos físico-químicos), variando a fração rotulada do treino entre 5% e 40%.

O pipeline é reprodutível: partição estratificada fixa, pré-processamento ajustado só no treino, cinco sementes por cenário e as mesmas partições rotuladas para os três métodos. Testes automatizados verificam a integridade dos dados, a ausência de vazamento do conjunto de teste e as comparações estatísticas pareadas.

## Pergunta de pesquisa

> Como a quantidade de exemplos rotulados influencia o desempenho de diferentes técnicas semissupervisionadas na classificação da potabilidade da água?

## Principais resultados

- O **Label Spreading** ($k$-NN, $k=7$, $\alpha=0{,}8$) obteve o maior Macro-F1 médio nos quatro cenários avaliados, atingindo **0,5149 ± 0,0117** com 20% dos exemplos de treino rotulados.
- Nas comparações pareadas contra o baseline, o Label Spreading venceu nas 5 sementes em 20% e 40% de rótulos, com intervalos de confiança t (95%) positivos para a diferença média em Macro-F1. Com apenas 5 repetições por cenário, o teste exato de sinais resulta em $p = 0{,}0625$, indicando vantagem prática consistente, mas sem rejeição da hipótese nula ao nível de 5%.
- O **Self-Training** não superou o baseline de forma consistente. Com poucos rótulos (5%), incorporou em média 2.255,8 pseudorrótulos (cerca de 90,6% dos dados não rotulados), reforçando o viés para a classe majoritária.
- Como o conjunto é desbalanceado (60,99% não potável e 39,01% potável), **Macro-F1** e **acurácia balanceada** foram usadas como métricas principais, complementadas por matrizes de confusão.

| Modelo | Rótulos | Macro-F1 | Acurácia balanceada | Acurácia |
|---|---:|---:|---:|---:|
| Baseline (Regressão Logística) | 5% | 0,4681 ± 0,0315 | 0,5097 ± 0,0223 | 0,5890 ± 0,0262 |
| Baseline (Regressão Logística) | 10% | 0,4418 ± 0,0433 | 0,5123 ± 0,0139 | 0,6055 ± 0,0066 |
| Baseline (Regressão Logística) | 20% | 0,4214 ± 0,0267 | 0,5119 ± 0,0104 | 0,6134 ± 0,0072 |
| Baseline (Regressão Logística) | 40% | 0,4045 ± 0,0251 | 0,5081 ± 0,0087 | 0,6134 ± 0,0049 |
| Self-Training (Regressão Logística) | 5% | 0,4615 ± 0,0169 | 0,5042 ± 0,0151 | 0,5826 ± 0,0293 |
| Self-Training (Regressão Logística) | 10% | 0,4433 ± 0,0273 | 0,5067 ± 0,0194 | 0,5976 ± 0,0218 |
| Self-Training (Regressão Logística) | 20% | 0,4081 ± 0,0178 | 0,5069 ± 0,0053 | 0,6107 ± 0,0092 |
| Self-Training (Regressão Logística) | 40% | 0,4260 ± 0,0515 | 0,5136 ± 0,0155 | 0,6128 ± 0,0084 |
| Label Spreading (k-NN, k=7) | 5% | **0,4833 ± 0,0246** | 0,5047 ± 0,0188 | 0,5668 ± 0,0219 |
| Label Spreading (k-NN, k=7) | 10% | **0,4860 ± 0,0277** | **0,5174 ± 0,0095** | 0,5893 ± 0,0077 |
| Label Spreading (k-NN, k=7) | 20% | **0,5149 ± 0,0117** | **0,5370 ± 0,0100** | 0,6064 ± 0,0112 |
| Label Spreading (k-NN, k=7) | 40% | **0,5092 ± 0,0187** | **0,5372 ± 0,0181** | 0,6116 ± 0,0201 |

![Macro-F1 por proporção de rótulos](figures/experiment_macro_f1_vs_labeled_ratio.png)

| Acurácia balanceada | Pseudorrótulos adicionados pelo Self-Training |
|---|---|
| ![Acurácia balanceada](figures/experiment_balanced_accuracy_vs_labeled_ratio.png) | ![Pseudorrótulos](figures/pseudolabels_added_evolution.png) |

![Matrizes de confusão com 5% de rótulos](figures/confusion_matrices_5_percent.png)

As tabelas completas estão em [results/experimental_summary_metrics.csv](results/experimental_summary_metrics.csv), [results/experimental_runs_detailed.csv](results/experimental_runs_detailed.csv) e [results/paired_macro_f1_comparisons.csv](results/paired_macro_f1_comparisons.csv).

## Tecnologias

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.9+ |
| Dados | pandas, NumPy |
| Modelos | scikit-learn (`LogisticRegression`, `SelfTrainingClassifier`, `LabelSpreading`) |
| Estatística | SciPy (IC t 95%, teste de sinais exato) |
| Gráficos | Matplotlib, Seaborn |
| Relatório | Jupyter/nbconvert, ReportLab (PDF) |
| Testes | unittest |

## Estrutura do repositório

```text
data/
  water_potability.csv                       Dataset Water Potability (Kaggle)
figures/
  *.png                                      Gráficos da EDA e dos resultados
results/
  experimental_runs_detailed.csv             Resultados das 60 execuções individuais
  experimental_summary_metrics.csv           Médias e desvios-padrão por cenário
  paired_macro_f1_comparisons.csv            Comparações pareadas contra o baseline
  confusion_matrices_data.json               Matrizes de confusão (cenários de 5% e 40%)
src/
  data_loader.py                             Leitura e validação do CSV
  preprocessing.py                           Partição estratificada, imputação e escala
  models.py                                  Definição dos três classificadores
  experiment.py                              Execução das 60 rodadas e métricas
  statistical_analysis.py                    Diferenças pareadas, IC 95% e teste de sinais
  visualization.py                           Geração dos gráficos
tests/
  test_pipeline.py                           Testes de integridade e ausência de vazamento
  test_statistical_analysis.py               Testes das comparações pareadas
run_experiments.py                           Script principal do experimento
generate_pdf_report.py                       Geração do relatório resumido em PDF
experimento_agua_semissupervisionado.ipynb   Notebook interativo com análises e gráficos
relatorio_tecnico.md                         Relatório técnico completo
relatorio_tecnico.pdf                        Versão resumida em PDF
requirements.txt                             Dependências do projeto
```

## Como executar

Crie um ambiente virtual com Python 3.9+ e instale as dependências:

```bash
git clone https://github.com/EduardoLazaroo/water-quality-semi-supervised.git
cd water-quality-semi-supervised
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Executar os testes unitários:

```bash
python -m unittest discover -s tests -v
```

Executar o experimento completo (60 rodadas, atualização dos CSVs em `results/` e dos gráficos em `figures/`):

```bash
python run_experiments.py
```

Os 5 testes e o experimento completo rodam em poucos segundos (cerca de 6 s em um notebook com CPU comum).

Reexecutar o notebook:

```bash
python -m nbconvert --to notebook --execute --inplace experimento_agua_semissupervisionado.ipynb
```

Regerar o relatório em PDF a partir dos resultados salvos:

```bash
python generate_pdf_report.py
```

## Resumo do protocolo experimental

- Separação estratificada de 80% para treino (2.620 amostras) e 20% para teste (656 amostras), com `random_state=42`.
- Imputação pela mediana (`SimpleImputer`) e padronização (`StandardScaler`) ajustadas somente no treino e aplicadas ao teste.
- Quatro proporções de exemplos rotulados no treino: 5%, 10%, 20% e 40% (os demais recebem o rótulo `-1`).
- Cinco sementes por cenário (`42, 101, 202, 303, 404`), totalizando 60 execuções.
- Em cada cenário e semente, os três métodos recebem exatamente a mesma partição de exemplos rotulados e não rotulados.
- O conjunto de teste permanece isolado durante todo o pré-processamento, treinamento, propagação de rótulos e escolha de pseudorrótulos.

## Autores

**Eduardo Lázaro** — [GitHub](https://github.com/EduardoLazaroo) · [LinkedIn](https://www.linkedin.com/in/eduardo-lazaroo/)  
**Bruno Pavan** — coautor do trabalho

## Licença

Código distribuído sob a licença MIT. Veja [LICENSE](LICENSE). O dataset *Water Potability* é público (Kaggle) e mantém a licença original.
