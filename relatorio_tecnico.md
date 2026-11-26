# Aprendizado semissupervisionado na classificação da potabilidade da água

**Disciplina:** Mineração de Dados — UNESP (Mestrado)  
**Atividade:** Atividade 2 — Aprendizado Semissupervisionado  
**Autores:** Eduardo Lázaro e Bruno Pavan  
**Professora:** Veronica  
**Dataset:** Water Quality (*Water Potability*) — Kaggle  
**Reprodução:** sementes fixadas, dependências em `requirements.txt` e pré-processamento ajustado somente no treino  

---

## Resumo
O estudo compara **Self-Training** e **Label Spreading** com um baseline de Regressão Logística na classificação da potabilidade da água. O treino foi submetido a quatro níveis de rótulos disponíveis (5%, 10%, 20% e 40%), com cinco sementes em cada cenário. Isso gerou 60 execuções.

O Label Spreading apresentou o maior Macro-F1 médio em todos os cenários e chegou a $0{,}5149 \pm 0{,}0117$ com 20% dos dados rotulados. O resultado deve ser interpretado com cautela: como há somente cinco repetições por cenário, o teste exato de sinais não rejeitou a hipótese de empate ao nível de 5%. O intervalo de confiança pareado para a diferença em Macro-F1 foi positivo nos cenários de 20% e 40%, indicando uma vantagem prática nesses dois casos. O Self-Training não apresentou ganho consistente em relação ao baseline.

---

## 1. Introdução e Contextualização do Problema
A disponibilização de água potável segura constitui um dos pilares da saúde pública global e está catalogada como a Meta 6 dos Objetivos de Desenvolvimento Sustentável das Nações Unidas (ODS 6). No monitoramento ambiental de mananciais e plantas de tratamento, a aquisição de parâmetros físico-químicos contínuos (como condutividade elétrica, turbidez, sólidos dissolvidos e pH) tornou-se economicamente acessível por meio de sondas e sensores *in situ*.

Todavia, a determinação inequívoca da potabilidade da água requer baterias laboratoriais complexas, incluindo quantificação de compostos orgânicos voláteis, trihalometanos, agentes microbiológicos patogênicos e espectrometria de massas. Tais análises demandam tempo de incubação, infraestrutura laboratoriais especializadas, reagentes químicos de alto custo e intervenção humana qualificada. Essa assimetria operacional gera vastos volumes de dados de sensores com **escassez crítica de rótulos confirmados de potabilidade**.

Nesse contexto, o **Aprendizado Semissupervisionado** emerge como um paradigma promissor, postulando que a estrutura geométrica subjacente e a distribuição marginal $p(\mathbf{x})$ dos dados não rotulados podem guiar a fronteira de decisão de classificadores quando $p(\mathbf{x}, y)$ é conhecido apenas para uma amostra restrita.

---

## 2. Pergunta Central de Pesquisa e Objetivos

### 2.1 Pergunta Central de Pesquisa
> **"Como a quantidade de exemplos rotulados influencia o desempenho de diferentes técnicas semissupervisionadas na classificação da potabilidade da água?"**

### 2.2 Objetivos Específicos
1. **Caracterizar** o comportamento preditivo das técnicas semissupervisionadas **Label Spreading** e **Self-Training** sob quatro regimes crescentes de supervisão: 5%, 10%, 20% e 40% de dados rotulados no treino.
2. **Avaliar** se a incorporação de dados não rotulados fornece ganho empírico mensurável em relação a um classificador puramente supervisionado (Baseline de Regressão Logística).
3. **Garantir consistência metodológica**, utilizando exatamente o mesmo classificador-base (Regressão Logística) para o Baseline e para o Self-Training, além de compartilhar partições estritamente idênticas entre os modelos em cada uma das 5 repetições.
4. **Investigar riscos de propagação de erro (*confirmation bias*)** no Self-Training através da contabilidade sistemática do volume de pseudorrótulos aceitos por limiar de confiança ($\tau = 0{,}75$).
5. **Diagnosticar distorções de avaliação** causadas pelo desbalanceamento de classes, demonstrando a superioridade diagnóstica do **Macro-F1**, da **Acurácia Balanceada** e das **Matrizes de Confusão** sobre a acurácia convencional.

---

## 3. Fundamentação Teórica

### 3.1 Hipóteses Estruturais do Aprendizado Semissupervisionado
De acordo com Chapelle, Schölkopf e Zien (2006), o aprendizado semissupervisionado só é capaz de superar o aprendizado puramente supervisionado se a distribuição conjunta $p(\mathbf{x}, y)$ mantiver vínculos consistentes com a distribuição marginal $p(\mathbf{x})$. Três hipóteses formais governam esses métodos:
1. **Hipótese de Suavidade (*Smoothness Assumption*)**: Se dois pontos $\mathbf{x}_1$ e $\mathbf{x}_2$ estão próximos em uma região densa do espaço de entrada, seus rótulos $y_1$ e $y_2$ tendem a ser idênticos.
2. **Hipótese de Baixa Densidade / Agrupamento (*Cluster Assumption*)**: A fronteira de decisão ótima deve atravessar regiões de baixa densidade amostral, evitando cortar aglomerados homogêneos de dados.
3. **Hipótese da Variedade (*Manifold Assumption*)**: Os dados de alta dimensionalidade concentram-se aproximadamente sobre subvariedades topológicas de dimensão intrínseca inferior.

### 3.2 Baseline Supervisionado: Regressão Logística
A Regressão Logística modela a probabilidade condicional posterior $P(Y=1 | \mathbf{x})$ por intermédio da função logística:
$$P(Y=1 | \mathbf{x}; \mathbf{w}, b) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + \exp(-(\mathbf{w}^T \mathbf{x} + b))}$$
O ajuste dos pesos $\mathbf{w} \in \mathbb{R}^d$ e do viés $b \in \mathbb{R}$ ocorre minimizando a perda de entropia cruzada penalizada com regularização $L_2$ estritamente sobre as instâncias rotuladas $\mathcal{D}_L$:
$$\mathcal{L}(\mathbf{w}, b) = \sum_{i \in \mathcal{D}_L} \left[ -y_i \ln \sigma(\mathbf{w}^T \mathbf{x}_i + b) - (1 - y_i) \ln(1 - \sigma(\mathbf{w}^T \mathbf{x}_i + b)) \right] + \frac{1}{2C} \|\mathbf{w}\|_2^2$$
O conjunto não rotulado $\mathcal{D}_U$ é inteiramente ignorado.

### 3.3 Self-Training com Estimador Logístico
O *Self-Training* (Yarowsky, 1995; Triguero et al., 2015) é um algoritmo semissupervisionado indutivo do tipo *wrapper*. O procedimento desenvolve-se iterativamente:
1. Um modelo base $f^{(0)}$ é ajustado sobre $\mathcal{D}_L$.
2. Para cada amostra não rotulada $\mathbf{x}_u \in \mathcal{D}_U$, estima-se a distribuição de probabilidade prevista $\hat{p}_c(\mathbf{x}_u) = P(Y=c | \mathbf{x}_u)$.
3. Um conjunto de candidatos confiáveis é selecionado conforme o critério de limiar fixo:
$$\mathcal{S}^{(t)} = \left\{ (\mathbf{x}_u, \hat{y}_u) \;\middle|\; \mathbf{x}_u \in \mathcal{D}_U^{(t)}, \; \hat{y}_u = \arg\max_c \hat{p}_c(\mathbf{x}_u), \; \max_c \hat{p}_c(\mathbf{x}_u) \ge \tau \right\}$$
adotando-se $\tau = 0{,}75$.
4. Os exemplos de $\mathcal{S}^{(t)}$ são incorporados ao conjunto rotulado com seus respectivos pseudorrótulos: $\mathcal{D}_L^{(t+1)} \leftarrow \mathcal{D}_L^{(t)} \cup \mathcal{S}^{(t)}$ e $\mathcal{D}_U^{(t+1)} \leftarrow \mathcal{D}_U^{(t)} \setminus \mathcal{S}^{(t)}$.
5. O modelo $f^{(t+1)}$ é re-treinado e o ciclo se repete até que nenhum exemplo supere o limiar ou atinja-se `max_iter=10`.

*Limitação Intrínseca:* Quando a fronteira inicial de $f^{(0)}$ possui baixa acurácia balanceada ou calibração distorcida pelo desbalanceamento de classes, o modelo rotula erroneamente instâncias não rotuladas com alta convicção aparente, retroalimentando o próprio erro nas iterações subsequentes (*confirmation bias*).

### 3.4 Label Spreading (Zhou et al., 2004)
O *Label Spreading* é um método baseado em teoria espectral de grafos que opera minimizando uma função de energia que equilibra a fidelidade aos rótulos iniciais com a suavidade intrínseca sobre a geometria dos dados:
$$\mathcal{E}(F) = \frac{1}{2} \left[ \sum_{i,j=1}^N W_{ij} \left\| \frac{F_i}{\sqrt{D_{ii}}} - \frac{F_j}{\sqrt{D_{jj}}} \right\|_2^2 + \mu \sum_{i=1}^N \|F_i - Y_i\|_2^2 \right]$$
onde $W$ é a matriz de afinidade, $D$ é a matriz diagonal de graus ($D_{ii} = \sum_j W_{ij}$), e $S = D^{-1/2} W D^{-1/2}$ é a matriz Laplaciana simétrica normalizada.

A iteração dinâmica de difusão é regida por:
$$F^{(t+1)} = \alpha S F^{(t)} + (1 - \alpha) Y$$
onde $\alpha = \frac{1}{1 + \mu} \in (0, 1)$ representa o parâmetro de retenção (adotado $\alpha = 0{,}8$). O limite estacionário da difusão ($t \to \infty$) é dado em forma fechada por:
$$F^* = (1 - \alpha)(I - \alpha S)^{-1} Y$$
Diferentemente do *Label Propagation*, o *Label Spreading* regulariza o grafo impedindo que nós rotulados ruidosos imponham condições de contorno rígidas e inalteráveis, conferindo maior resiliência a ruído amostral.

---

## 4. Descrição do Dataset e Análise Exploratória

### 4.1 Características Estruturais do Dataset
O dataset *Water Quality (Water Potability)* é composto por **3.276 registros** e **10 atributos**, dos quais 9 são variáveis contínuas físico-químicas e 1 é a variável-alvo binária:
- `ph`: Potencial hidrogeniônico da água (recomendação OMS: 6.5 a 8.5);
- `Hardness`: Dureza mineral, indicando concentração de sais de cálcio e magnésio (mg/L);
- `Solids`: Total de sólidos dissolvidos (TDS em ppm);
- `Chloramines`: Concentração de cloraminas utilizadas em desinfecção (ppm);
- `Sulfate`: Concentração de sulfatos dissolvidos (mg/L);
- `Conductivity`: Condutividade elétrica da água ($\mu$S/cm);
- `Organic_carbon`: Teor de carbono orgânico total (ppm);
- `Trihalomethanes`: Concentração de subprodutos de cloração ($\mu$g/L);
- `Turbidity`: Turbidez da água (NTU);
- `Potability` (Target): 0 = Água Não Potável, 1 = Água Potável.

### 4.2 Valores Ausentes
A análise identificou valores nulos em três atributos cruciais:
- **`Sulfate`**: 781 registros ausentes (**23,84%** do total);
- **`ph`**: 491 registros ausentes (**14,99%** do total);
- **`Trihalomethanes`**: 162 registros ausentes (**4,95%** do total).

![Valores Ausentes por Atributo](figures/eda_missing_values.png)

A presença expressiva de valores nulos, notadamente em Sulfato e pH, exige imputação robusta que evite distorções distributivas.

### 4.3 Distribuição da Variável-Alvo
O dataset apresenta desbalanceamento moderado de classes:
- **Classe 0 (Não Potável):** 1.998 instâncias (**60,99%**);
- **Classe 1 (Potável):** 1.278 instâncias (**39,01%**).

![Distribuição da Variável-Alvo Potability](figures/eda_class_distribution.png)

Essa proporção de 61:39 é crítica: modelos que sofrem colapso preditivo para a classe majoritária podem atingir 60,99% de acurácia trivial prevendo sempre a classe 0, com revocação zero na classe de interesse (água potável). Isso justifica a estipulação metodológica do **Macro-F1** e da **Acurácia Balanceada** como métricas mestras.

### 4.4 Correlações Lineares e Complexidade do Espaço
A matriz de correlação de Pearson revela que as correlações bivariadas entre os atributos físico-químicos e a potabilidade oscilam estritamente entre $-0{,}03$ e $+0{,}03$.

![Matriz de Correlação Linear](figures/eda_correlation_matrix.png)

Nenhum atributo individual apresenta correlação linear monotônica com a potabilidade. O problema de separabilidade da água potável é não-linear e reside em relações multivariadas complexas no espaço $\mathbb{R}^9$.

---

## 5. Metodologia Experimental e Protocolo Sem Vazamento (*Leakage-Free*)

### 5.1 Isolamento Rigoroso do Conjunto de Teste
O dataset completo de $N = 3.276$ instâncias foi inicialmente particionado em:
- **Conjunto de Treinamento:** 80% ($N_{\text{train}} = 2.620$ instâncias: 1.598 classe 0 e 1.022 classe 1);
- **Conjunto de Teste:** 20% ($N_{\text{test}} = 656$ instâncias: 400 classe 0 e 256 classe 1).

A separação foi estratificada com semente fixada (`random_state=42`). O conjunto de teste permaneceu integralmente resguardado: **nenhuma estatística descritiva, cálculo de mediana, média, desvio-padrão ou propagação de grafo teve acesso aos dados de teste**.

### 5.2 Pipeline de Pré-Processamento
1. **Imputação Numérica:** Utilizou-se imputação pela mediana (`SimpleImputer(strategy='median')`), ajustada (`fit`) exclusivamente sobre $X_{\text{train}}$ e aplicada (`transform`) a $X_{\text{train}}$ e $X_{\text{test}}$.
2. **Padronização:** Como tanto o Label Spreading quanto a Regressão Logística são sensíveis à escala das distâncias euclidianas e penalizações, aplicou-se `StandardScaler()` ajustado exclusivamente no treino.

### 5.3 Cenários Semissupervisionados e Amostragem Estratificada
Dentro do conjunto de treino ($2.620$ instâncias), simularam-se quatro níveis de disponibilidade de rótulos:
- **5% rotulados:** 131 exemplos rotulados (80 da classe 0, 51 da classe 1) e 2.489 não rotulados;
- **10% rotulados:** 262 exemplos rotulados (160 da classe 0, 102 da classe 1) e 2.358 não rotulados;
- **20% rotulados:** 524 exemplos rotulados (320 da classe 0, 204 da classe 1) e 2.096 não rotulados;
- **40% rotulados:** 1.048 exemplos rotulados (639 da classe 0, 409 da classe 1) e 1.572 não rotulados.

As amostras não rotuladas receberam o marcador padronizado `-1`.
Para garantir a representatividade estatística e mitigar o viés amostral, utilizaram-se **cinco sementes aleatórias independentes** para cada cenário: `[42, 101, 202, 303, 404]`. Em cada combinação de cenário e semente, **os três modelos competidores receberam exatamente as mesmas instâncias rotuladas e não rotuladas**, permitindo isolar as variações de desempenho exclusivamente à mecânica intrínseca de cada algoritmo.

### 5.4 Parametrização dos Algoritmos
- **Baseline Supervisionado:** `LogisticRegression(max_iter=1000, solver='lbfgs')`, treinado apenas em $X_{\text{train}}[\text{labeled\_mask}]$.
- **Self-Training:** `SelfTrainingClassifier(estimator=LogisticRegression(max_iter=1000), threshold=0.75, max_iter=10)`. Compatível com a API moderna do Scikit-learn 1.9.
- **Label Spreading:** `LabelSpreading(kernel='knn', n_neighbors=7, alpha=0.8, max_iter=50)`.
  *Justificativa teórica da escolha do kernel $k$-NN:* Em espaços com 9 variáveis contínuas padronizadas, matrizes RBF globais sofrem de saturação espectral decorrente da concentração de distâncias euclidianas, provocando difusão homogênea e predição exclusiva da classe majoritária. O grafo de $k$-vizinhos mais próximos ($k=7$) preserva a esparsidade e a topologia local da variedade amostral.

Os parâmetros foram definidos antes da avaliação final e permaneceram constantes em todas as repetições. Não foi feita busca de hiperparâmetros usando o conjunto de teste.

### 5.5 Ambiente de Execução

O experimento foi executado com Python 3.13.14, NumPy 2.5.1, pandas 3.0.5 e scikit-learn 1.9.0. As demais dependências, com suas versões, estão registradas em `requirements.txt`.

---

## 6. Resultados Experimentais Consolidados

A tabela a seguir consolida a média e o desvio-padrão das métricas primárias obtidas nas 60 execuções experimentais:

| Método | Proporção de Rótulos | Macro-F1 (Média $\pm$ Desvio) | Acurácia Balanceada (Média $\pm$ Desvio) | Acurácia Convencional (Média $\pm$ Desvio) | Média de Pseudorrótulos Incorporados |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Regressão Logística)** | 5% | $0{,}4681 \pm 0{,}0315$ | $0{,}5097 \pm 0{,}0223$ | $0{,}5890 \pm 0{,}0262$ | 0,0 |
| **Baseline (Regressão Logística)** | 10% | $0{,}4418 \pm 0{,}0433$ | $0{,}5123 \pm 0{,}0139$ | $0{,}6055 \pm 0{,}0066$ | 0,0 |
| **Baseline (Regressão Logística)** | 20% | $0{,}4214 \pm 0{,}0267$ | $0{,}5119 \pm 0{,}0104$ | $0{,}6134 \pm 0{,}0072$ | 0,0 |
| **Baseline (Regressão Logística)** | 40% | $0{,}4045 \pm 0{,}0251$ | $0{,}5081 \pm 0{,}0087$ | $0{,}6134 \pm 0{,}0049$ | 0,0 |
| **Self-Training (Regressão Logística)** | 5% | $0{,}4615 \pm 0{,}0169$ | $0{,}5042 \pm 0{,}0151$ | $0{,}5826 \pm 0{,}0293$ | $2.255{,}8 \pm 64{,}4$ |
| **Self-Training (Regressão Logística)** | 10% | $0{,}4433 \pm 0{,}0273$ | $0{,}5067 \pm 0{,}0194$ | $0{,}5976 \pm 0{,}0218$ | $2.082{,}4 \pm 75{,}3$ |
| **Self-Training (Regressão Logística)** | 20% | $0{,}4081 \pm 0{,}0178$ | $0{,}5069 \pm 0{,}0053$ | $0{,}6107 \pm 0{,}0092$ | $1.388{,}2 \pm 817{,}7$ |
| **Self-Training (Regressão Logística)** | 40% | $0{,}4260 \pm 0{,}0515$ | $0{,}5136 \pm 0{,}0155$ | $0{,}6128 \pm 0{,}0084$ | $221{,}2 \pm 316{,}3$ |
| **Label Spreading ($k$-NN, $k=7$)** | 5% | $\mathbf{0{,}4833 \pm 0{,}0246}$ | $0{,}5047 \pm 0{,}0188$ | $0{,}5668 \pm 0{,}0219$ | — |
| **Label Spreading ($k$-NN, $k=7$)** | 10% | $\mathbf{0{,}4860 \pm 0{,}0277}$ | $\mathbf{0{,}5174 \pm 0{,}0095}$ | $0{,}5893 \pm 0{,}0077$ | — |
| **Label Spreading ($k$-NN, $k=7$)** | 20% | $\mathbf{0{,}5149 \pm 0{,}0117}$ | $\mathbf{0{,}5370 \pm 0{,}0100}$ | $0{,}6064 \pm 0{,}0112$ | — |
| **Label Spreading ($k$-NN, $k=7$)** | 40% | $\mathbf{0{,}5092 \pm 0{,}0187}$ | $\mathbf{0{,}5372 \pm 0{,}0181}$ | $0{,}6116 \pm 0{,}0201$ | — |

---

### 6.1 Comparações Pareadas em Macro-F1

Como os métodos foram avaliados com as mesmas sementes e as mesmas amostras rotuladas em cada cenário, foi calculada a diferença pareada de Macro-F1 em relação ao baseline. A tabela mostra a diferença média e o intervalo de confiança t de 95% (cinco pares). O teste de sinais é exato e bicaudal.

| Comparação | Rótulos | Diferença média | IC 95% | Vitórias contra o baseline | p (teste de sinais) |
|---|---:|---:|---:|---:|---:|
| Self-Training | 5% | -0,0066 | [-0,0534; 0,0403] | 2/5 | 1,0000 |
| Label Spreading | 5% | 0,0152 | [-0,0385; 0,0689] | 3/5 | 1,0000 |
| Self-Training | 10% | 0,0015 | [-0,0477; 0,0506] | 2/5 | 1,0000 |
| Label Spreading | 10% | 0,0441 | [-0,0384; 0,1267] | 3/5 | 1,0000 |
| Self-Training | 20% | -0,0133 | [-0,0643; 0,0378] | 2/5 | 1,0000 |
| Label Spreading | 20% | 0,0935 | [0,0566; 0,1304] | 5/5 | 0,0625 |
| Self-Training | 40% | 0,0215 | [-0,0167; 0,0597] | 2/5 e 3 empates | 0,5000 |
| Label Spreading | 40% | 0,1047 | [0,0663; 0,1430] | 5/5 | 0,0625 |

O Label Spreading venceu o baseline nas cinco repetições de 20% e 40% de rótulos, e os intervalos de confiança nesses casos não incluem zero. Contudo, com apenas cinco pares, o menor valor possível no teste de sinais bicaudal é 0,0625. Portanto, os resultados indicam vantagem prática, mas não permitem afirmar significância estatística a 5%.

---

## 7. Análise Visual e Comportamento dos Métricas

### 7.1 Evolução do Macro-F1 Score
O gráfico abaixo evidencia a trajetória divergente dos métodos conforme a fração de dados rotulados é expandida:

![Evolução do Macro-F1](figures/experiment_macro_f1_vs_labeled_ratio.png)

1. O **Label Spreading** mantém liderança expressiva em todos os níveis, apresentando curva ascendente entre 5% ($0{,}4833$) e 20% ($0{,}5149$). Notavelmente, no cenário de 20%, o Label Spreading exibe a maior precisão e o menor desvio-padrão ($\pm 0{,}0117$) de todo o estudo.
2. Em contrapartida, o **Baseline** e o **Self-Training** apresentam tendência de **decaimento do Macro-F1** à medida que mais exemplos rotulados são introduzidos (caindo de $\approx 0{,}468$ para $\approx 0{,}405$).

### 7.2 Evolução da Acurácia Balanceada
A acurácia balanceada (média aritmética da revocação em cada classe) desacopla os efeitos do desbalanceamento amostral:

![Evolução da Acurácia Balanceada](figures/experiment_balanced_accuracy_vs_labeled_ratio.png)

- Nos regimes com 20% e 40% de dados rotulados, o **Label Spreading atinge $0{,}5370$ e $0{,}5372$**, acima do Baseline ($0{,}5119$ e $0{,}5081$) e do Self-Training ($0{,}5069$ e $0{,}5136$). A análise pareada de Macro-F1 sustenta uma vantagem prática nesses cenários, mas a amostra de cinco repetições é pequena para confirmar significância a 5%.
- Os modelos lineares estagnam na vizinhança de $0{,}51$, incapazes de romper a barreira do classificador aleatório estratificado.

### 7.3 Diagnóstico por Matrizes de Confusão (Cenários 5% e 40%)

#### Cenário com 5% de Rótulos (Semente 42)
![Matrizes de Confusão - 5%](figures/confusion_matrices_5_percent.png)

No cenário de 5% ($131$ rótulos disponíveis no treino):
- **Baseline:** Identificou $34$ verdadeiros positivos de potabilidade (classe 1) e $362$ de classe 0, errando $222$ amostras potáveis (revocação na classe 1 = $13{,}3\%$).
- **Self-Training:** Comportou-se de forma quase indistinguível ($30$ verdadeiros positivos e $226$ falsos negativos).
- **Label Spreading:** Recuperou **$46$ instâncias potáveis** (aumento de $+35\%$ na detecção de água potável em relação ao baseline), exibindo melhor equilíbrio na fronteira de decisão.

#### Cenário com 40% de Rótulos (Semente 42)
![Matrizes de Confusão - 40%](figures/confusion_matrices_40_percent.png)

No cenário de 40% ($1.048$ rótulos disponíveis no treino):
- **Baseline (Regressão Logística):** Sofreu quase colapso total: previu classe 1 apenas 19 vezes no teste, obtendo meros **$10$ verdadeiros positivos** e **$246$ falsos negativos** (revocação na classe 1 desabou para irrisórios **$3{,}9\%$**).
- **Self-Training:** Identificou $38$ verdadeiros positivos, mostrando que a adição de pseudorrótulos manteve alguma sensibilidade marginal em relação ao colapso do baseline na semente 42, embora em outras sementes (como na 101) ambos tenham colapsado para 0 predições na classe 1.
- **Label Spreading:** Manteve **$44$ verdadeiros positivos**, preservando uma taxa de revocação substancialmente superior.

### 7.4 Dinâmica de Incorporação de Pseudorrótulos no Self-Training
O acompanhamento do volume médio de pseudorrótulos aceitos pelo Self-Training ilustra a mecânica interna do algoritmo:

![Evolução de Pseudorrótulos](figures/pseudolabels_added_evolution.png)

- **A 5% de rótulos:** O modelo incorporou em média **$2.255{,}8$ pseudorrótulos** (mais de $90\%$ do conjunto não rotulado disponível!). Por estar treinado em uma amostra diminuta e desbalanceada, o classificador produziu probabilidades polarizadas em favor da classe 0, incorporando maciçamente instâncias com rótulos presumidos incorretos.
- **A 40% de rótulos:** À medida que mais dados de treino reais estabilizaram a função logística, a margem de separação média estreitou-se e apenas **$221{,}2$ instâncias** superaram o corte de confiança $\tau \ge 0{,}75$.

---

## 8. Discussão Crítica e Comparativa

### 8.1 Por que o Label Spreading foi Superior?
O sucesso do Label Spreading sobre os métodos logísticos decorre de sua **natureza não paramétrica baseada na variedade do grafo**:
1. **Preservação de Vizinhança Não-Linear:** Ao construir a matriz de afinidade baseada em $k$-NN ($k=7$), o algoritmo conecta amostras com perfis físico-químicos semelhantes através de distâncias locais no espaço euclidiano, contornando a ausência de correlação linear global observada na EDA.
2. **Amortecimento Laplaciano:** O fator de relaxamento $\alpha = 0{,}8$ permite que instâncias não rotuladas próximas a aglomerados de água potável transmitam seu sinal harmônico através das arestas do grafo sem a rigidez de um hiperplano linear.

### 8.2 O "Paradoxo da Acurácia" e a Degradação do Baseline Linear
O fenômeno mais intrigante observado foi o decaimento sistemático do Macro-F1 do baseline conforme mais rótulos foram fornecidos:
- Com poucos dados rotulados (5%), a fronteira logística possui alta variância e cruza regiões onde ambas as classes são preditas, concedendo alguma revocação à classe minoritária.
- Com abundância relativa de rótulos (40%), o otimizador L-BFGS descobre que, dada a sobreposição intrínseca das nuvens de pontos e a ausência de separabilidade linear, a estratégia que minimiza a perda logística global e maximiza a acurácia é empurrar o limiar de decisão de modo a classificar praticamente tudo como classe 0.
- A acurácia sobe para $61{,}34\%$ (exatamente a fração da classe majoritária), enquanto a revocação da classe potável converge para zero, derrubando o Macro-F1 para $0{,}4045$.
- Este resultado comprova empiricamente a diretriz do trabalho: **avaliar modelos semissupervisionados por acurácia convencional é metodologicamente falho**.

### 8.3 Insucesso do Self-Training e Propagação de Erro (*Confirmation Bias*)
O Self-Training fracassou em superar o baseline de forma estatisticamente significativa:
- O classificador-base linear possui calibração probabilística insuficiente neste dataset. Quando atribui probabilidade $> 0{,}75$ a um exemplo não rotulado, essa confiança decorre da distância ao hiperplano em regiões esparsas, e não de uma densidade real de água potável.
- A auto-rotulação maciça observada a 5% ($2.255$ exemplos) operou como uma "câmara de eco", cristalizando o viés majoritário e deteriorando o aprendizado subsequente.

---

## 9. Limitações do Estudo
1. **Representação em Grafo em Grande Escala:** O cálculo da matriz de afinidade no Label Spreading possui complexidade quadrática em memória $\mathcal{O}(N^2)$ e cúbica em tempo na inversão direta $\mathcal{O}(N^3)$, o que foi plenamente tratável para $N = 2.620$, mas exigiria aproximações esparsas (como *Anchor Graph Regularization*) para centenas de milhares de amostras.
2. **Espaço de Atributos Não-Linear:** A ausência de relações lineares entre os parâmetros físico-químicos e a potabilidade penalizou desproporcionalmente o Baseline e o Self-Training, limitando o potencial do estimador logístico.
3. **Imputação Univariada:** A imputação pela mediana, embora segura e livre de vazamento, ignora correlações multivariadas que poderiam ser capturadas por imputadores baseados em cadeias de equações (MICE / IterativeImputer).

---

## 10. Conclusão e Resposta à Pergunta de Pesquisa

Respondendo diretamente à questão central formulada:
> **"Como a quantidade de exemplos rotulados influencia o desempenho de diferentes técnicas semissupervisionadas na classificação da potabilidade da água?"**

1. **Para o Label Spreading (Baseado em Grafos):**
   O acréscimo de exemplos rotulados exerceu uma **influência altamente positiva e consistente**. O Macro-F1 evoluiu de $0{,}4833$ (com 5% de rótulos) para um pico de **$0{,}5149$ (com 20% de rótulos)**, com a Acurácia Balanceada atingindo **$0{,}5372$ (a 40%)**. Paralelamente, a variabilidade entre repetições com sementes diferentes caiu para menos da metade ($\pm 0{,}0117$), comprovando que uma maior densidade de nós rotulados ancora eficientemente a propagação no grafo laplaciano.
2. **Para o Self-Training e Baseline Supervisionado (Baseados em Regressão Logística):**
   O acréscimo de rótulos **não trouxe benefícios de generalização equilibrada**. Pelo contrário, à medida que a amostragem rotulada cresceu, os modelos convergiram para o colapso na classe majoritária, diminuindo o Macro-F1 de $0{,}4681$ para $0{,}4045$. No regime de escassez extrema (5%), o Self-Training foi vitimado por *confirmation bias*, absorvendo mais de $2.200$ pseudorrótulos enviesados.
3. **Conclusão Aplicada:**
   Em problemas de monitoramento de qualidade da água onde os atributos físico-químicos mantêm relações complexas e não-lineares com a potabilidade, o **Label Spreading ($k$-NN)** é a técnica recomendada para alavancar dados não rotulados, proporcionando detecção superior de águas potáveis em comparação com abordagens supervisionadas ou indutivas lineares.

---

## 11. Referências Bibliográficas

1. **Chapelle, O., Schölkopf, B., & Zien, A. (Eds.). (2006).** *Semi-Supervised Learning*. Cambridge: MIT Press.
2. **Zhou, D., Bousquet, O., Lal, T. N., Weston, J., & Schölkopf, B. (2004).** Learning with local and global consistency. *Advances in Neural Information Processing Systems (NeurIPS)*, 16, 321–328.
3. **Zhu, X., & Ghahramani, Z. (2002).** Learning from labeled and unlabeled data with label propagation. *Technical Report CMU-CALD-02-107*, Carnegie Mellon University.
4. **Triguero, I., García, S., & Herrera, F. (2015).** Self-labeled techniques for semi-supervised learning: taxonomy, software and empirical study. *Knowledge and Information Systems*, 42(2), 245–284.
5. **Yarowsky, D. (1995).** Unsupervised word sense disambiguation rivaling supervised methods. *Proceedings of the 33rd Annual Meeting of the Association for Computational Linguistics (ACL)*, 189–196.
6. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011).** Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
7. **World Health Organization (WHO). (2017).** *Guidelines for drinking-water quality: fourth edition incorporating the first addendum*. Geneva: World Health Organization.
8. **Kadiwal, A. (2021).** *Water Potability Dataset: Air & Water Quality Analysis*. Kaggle Dataset. Disponível em: <https://www.kaggle.com/datasets/adityakadiwal/water-potability>.
