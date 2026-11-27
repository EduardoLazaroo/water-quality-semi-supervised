# Aprendizado semissupervisionado na classificação da potabilidade da água

**Disciplina:** Mineração de Dados — UNESP (Mestrado)  
**Atividade:** Atividade 2 — Aprendizado Semissupervisionado  
**Autores:** Eduardo Lázaro e Bruno Pavan  
**Professora:** Veronica  
**Dataset:** Water Quality (*Water Potability*) — Kaggle

## Resumo

Este trabalho compara duas técnicas de aprendizado semissupervisionado — **Self-Training** e **Label Spreading** — com um baseline supervisionado de **Regressão Logística** na classificação da potabilidade da água. O conjunto de treinamento foi avaliado sob quatro proporções de exemplos rotulados (5%, 10%, 20% e 40%), com cinco sementes aleatórias por cenário, totalizando 60 execuções.

O Label Spreading alcançou o maior Macro-F1 médio em todos os cenários, com pico de $0{,}5149 \pm 0{,}0117$ em 20% de rótulos, além da maior acurácia balanceada em 20% ($0{,}5370$) e 40% ($0{,}5372$). Nas comparações pareadas em Macro-F1, venceu o baseline nas cinco sementes nesses dois cenários, com intervalos de confiança t de 95% estritamente positivos. Como há apenas cinco repetições por cenário, o teste exato de sinais bicaudal resulta em $p = 0{,}0625$, indicando vantagem prática consistente, porém sem significância estatística ao nível de 5%. O Self-Training não trouxe ganho consistente sobre o baseline e incorporou grande volume de pseudorrótulos quando havia poucos dados rotulados.

## 1. Introdução

O monitoramento da qualidade da água para consumo humano é uma atividade central em saúde pública e integra a Meta 6 dos Objetivos de Desenvolvimento Sustentável da ONU (ODS 6). Em sistemas de monitoramento ambiental e estações de tratamento, medições físico-químicas básicas — como pH, condutividade elétrica, turbidez e sólidos dissolvidos — podem ser coletadas continuamente com sensores de baixo custo.

A confirmação de que uma amostra é própria para consumo, porém, depende de ensaios laboratoriais mais demorados e caros, que envolvem análises microbiológicas e quantificação de compostos orgânicos e subprodutos de desinfecção. Na prática, isso produz bases com muitos registros físico-químicos sem rótulo confirmado de potabilidade.

O aprendizado semissupervisionado busca lidar com esse tipo de cenário usando tanto os poucos exemplos rotulados quanto a distribuição marginal $p(\mathbf{x})$ dos exemplos não rotulados para ajustar a fronteira de decisão. Neste estudo, investigamos se essa abordagem traz ganho real no dataset *Water Potability* e como o comportamento dos algoritmos varia conforme a fração de rótulos disponíveis aumenta.

## 2. Pergunta de pesquisa e objetivos

A condução experimental foi organizada em torno da seguinte pergunta de pesquisa:

> Como a quantidade de exemplos rotulados influencia o desempenho de diferentes técnicas semissupervisionadas na classificação da potabilidade da água?

Os objetivos específicos do estudo são:

1. Comparar o desempenho de **Label Spreading** e **Self-Training** sob quatro níveis de supervisão no treino (5%, 10%, 20% e 40% de dados rotulados).
2. Verificar se o uso de exemplos não rotulados traz ganho sobre um classificador puramente supervisionado (**Regressão Logística**) treinado apenas com os rótulos disponíveis.
3. Manter a comparação controlada usando o mesmo classificador-base no Baseline e no Self-Training e garantindo a mesma partição de rótulos para os três métodos em cada uma das cinco sementes.
4. Acompanhar o número de pseudorrótulos aceitos pelo Self-Training (com limiar $\tau = 0{,}75$) para avaliar a ocorrência de propagação de erro (*confirmation bias*).
5. Analisar os efeitos do desbalanceamento de classes por meio de **Macro-F1**, **acurácia balanceada** e **matrizes de confusão**, mostrando os limites da acurácia convencional neste problema.

## 3. Fundamentação teórica

### 3.1 Premissas do aprendizado semissupervisionado

Segundo Chapelle, Schölkopf e Zien (2006), métodos semissupervisionados só conseguem extrair informação útil de dados não rotulados quando a distribuição marginal $p(\mathbf{x})$ carrega estrutura relacionada à distribuição condicional $p(y \mid \mathbf{x})$. Em geral, esses métodos apoiam-se em três hipóteses:

1. **Hipótese de suavidade (*smoothness assumption*):** pontos $\mathbf{x}_1$ e $\mathbf{x}_2$ próximos em uma região densa do espaço de atributos tendem a compartilhar o mesmo rótulo.
2. **Hipótese de agrupamento (*cluster assumption*):** a fronteira de decisão tende a passar por regiões de baixa densidade, evitando dividir agrupamentos coesos.
3. **Hipótese da variedade (*manifold assumption*):** os dados concentram-se próximos a subvariedades de menor dimensão dentro do espaço original de atributos.

### 3.2 Baseline supervisionado: Regressão Logística

A Regressão Logística estima a probabilidade condicional da classe positiva ($Y = 1$) por meio da função sigmoide:

$$P(Y = 1 \mid \mathbf{x}; \mathbf{w}, b) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + \exp(-(\mathbf{w}^T \mathbf{x} + b))}$$

Os parâmetros $\mathbf{w} \in \mathbb{R}^d$ e $b \in \mathbb{R}$ são ajustados minimizando a entropia cruzada binária com regularização $L_2$ apenas sobre o conjunto rotulado $\mathcal{D}_L$:

$$\mathcal{L}(\mathbf{w}, b) = \sum_{i \in \mathcal{D}_L} \left[ -y_i \ln \sigma(\mathbf{w}^T \mathbf{x}_i + b) - (1 - y_i) \ln\bigl(1 - \sigma(\mathbf{w}^T \mathbf{x}_i + b)\bigr) \right] + \frac{1}{2C} \|\mathbf{w}\|_2^2$$

Nesse baseline, o conjunto não rotulado $\mathcal{D}_U$ não é utilizado.

### 3.3 Self-Training com estimador logístico

O *Self-Training* (Yarowsky, 1995; Triguero et al., 2015) é uma abordagem indutiva iterativa do tipo *wrapper*:

1. Ajusta-se um classificador inicial $f^{(0)}$ sobre $\mathcal{D}_L$.
2. Para cada exemplo não rotulado $\mathbf{x}_u \in \mathcal{D}_U$, estimam-se as probabilidades de classe $\hat{p}_c(\mathbf{x}_u) = P(Y = c \mid \mathbf{x}_u)$.
3. Selecionam-se os exemplos cuja confiança supera o limiar $\tau = 0{,}75$:

$$\mathcal{S}^{(t)} = \left\{ (\mathbf{x}_u, \hat{y}_u) \;\middle|\; \mathbf{x}_u \in \mathcal{D}_U^{(t)}, \; \hat{y}_u = \arg\max_c \hat{p}_c(\mathbf{x}_u), \; \max_c \hat{p}_c(\mathbf{x}_u) \ge \tau \right\}$$

4. Os exemplos selecionados passam a integrar o conjunto de treino com seus pseudorrótulos: $\mathcal{D}_L^{(t+1)} \leftarrow \mathcal{D}_L^{(t)} \cup \mathcal{S}^{(t)}$ e $\mathcal{D}_U^{(t+1)} \leftarrow \mathcal{D}_U^{(t)} \setminus \mathcal{S}^{(t)}$.
5. O modelo é reajustado e o processo segue até que nenhum exemplo atinja o limiar ou até o limite de iterações (`max_iter=10`).

A principal limitação do método é o *confirmation bias*: se o modelo inicial tiver probabilidades mal calibradas ou viés acentuado para a classe majoritária, erros confiantes são incorporados ao conjunto de treino e reforçados nas iterações seguintes.

### 3.4 Label Spreading

O *Label Spreading* (Zhou et al., 2004) representa os exemplos como vértices de um grafo ponderado e minimiza uma função objetivo que equilibra suavidade local no grafo e aderência aos rótulos iniciais:

$$\mathcal{E}(F) = \frac{1}{2} \left[ \sum_{i,j=1}^N W_{ij} \left\| \frac{F_i}{\sqrt{D_{ii}}} - \frac{F_j}{\sqrt{D_{jj}}} \right\|_2^2 + \mu \sum_{i=1}^N \|F_i - Y_i\|_2^2 \right]$$

em que $W$ é a matriz de afinidade, $D$ é a matriz diagonal de graus ($D_{ii} = \sum_j W_{ij}$) e $S = D^{-1/2} W D^{-1/2}$ é a matriz normalizada do grafo. A atualização iterativa é dada por:

$$F^{(t+1)} = \alpha S F^{(t)} + (1 - \alpha) Y$$

onde $\alpha = \frac{1}{1 + \mu} \in (0, 1)$ controla a proporção de informação recebida dos vizinhos em relação aos rótulos iniciais $Y$ (neste trabalho, $\alpha = 0{,}8$, ou seja, 80% de difusão pelos vizinhos e 20% de retenção dos rótulos iniciais). No limite $t \to \infty$, a solução converge para:

$$F^* = (1 - \alpha)(I - \alpha S)^{-1} Y$$

Ao contrário do *Label Propagation* clássico, em que os nós rotulados permanecem fixos, o *Label Spreading* permite suavização também sobre esses nós, reduzindo a sensibilidade a ruído nos rótulos.

## 4. Dataset e análise exploratória

### 4.1 Características do conjunto de dados

O dataset *Water Potability* (Kadiwal, 2021) possui **3.276 amostras** e **10 colunas**, sendo 9 atributos numéricos físico-químicos e 1 variável-alvo binária:

- `ph`: potencial hidrogeniônico da água (faixa recomendada pela OMS: 6,5 a 8,5);
- `Hardness`: dureza da água, associada a sais de cálcio e magnésio (mg/L);
- `Solids`: total de sólidos dissolvidos (ppm);
- `Chloramines`: concentração de cloraminas (ppm);
- `Sulfate`: concentração de sulfatos dissolvidos (mg/L);
- `Conductivity`: condutividade elétrica ($\mu$S/cm);
- `Organic_carbon`: carbono orgânico total (ppm);
- `Trihalomethanes`: concentração de trihalometanos ($\mu$g/L);
- `Turbidity`: turbidez (NTU);
- `Potability` (alvo): `0` = não potável, `1` = potável.

### 4.2 Valores ausentes

Três atributos apresentam registros nulos:

- `Sulfate`: 781 ausentes (23,84%);
- `ph`: 491 ausentes (14,99%);
- `Trihalomethanes`: 162 ausentes (4,95%).

![Valores ausentes por atributo](figures/eda_missing_values.png)

Como a perda combinada ao remover linhas incompletas reduziria bastante o conjunto de dados, optou-se por imputação numérica pela mediana dentro do pipeline de pré-processamento.

### 4.3 Distribuição da variável-alvo

As classes não são equilibradas:

- **Classe 0 (não potável):** 1.998 amostras (60,99%);
- **Classe 1 (potável):** 1.278 amostras (39,01%).

![Distribuição da variável-alvo](figures/eda_class_distribution.png)

Nesse cenário, um classificador trivial que preveja sempre a classe 0 obtém cerca de 61% de acurácia com revocação nula na classe 1. Por isso, **Macro-F1** e **acurácia balanceada** foram adotadas como métricas centrais de avaliação.

### 4.4 Correlações lineares

A matriz de correlação de Pearson mostra valores muito próximos de zero entre todos os atributos individuais e a variável `Potability`, variando entre $-0{,}03$ e $+0{,}03$.

![Matriz de correlação de Pearson](figures/eda_correlation_matrix.png)

Isso indica ausência de relação linear simples entre qualquer variável isolada e a potabilidade, sugerindo que a separação entre as classes depende de combinações não lineares no espaço dos nove atributos.

## 5. Metodologia experimental

### 5.1 Separação treino/teste e prevenção de vazamento

As 3.276 amostras foram divididas de forma estratificada (`random_state=42`) em:

- **Treino (80%):** 2.620 amostras (1.598 da classe 0 e 1.022 da classe 1);
- **Teste (20%):** 656 amostras (400 da classe 0 — 60,98% — e 256 da classe 1 — 39,02%).

O conjunto de teste foi mantido completamente isolado: não entrou na estimação das medianas de imputação, nem nos parâmetros de padronização, nem na construção do grafo ou na seleção de pseudorrótulos.

### 5.2 Pré-processamento

1. **Imputação:** `SimpleImputer(strategy="median")` ajustado apenas em $X_{\text{train}}$ e aplicado em $X_{\text{train}}$ e $X_{\text{test}}$.
2. **Padronização:** `StandardScaler()` ajustado apenas no treino imputado e aplicado em seguida ao teste, garantindo escalas comparáveis para distâncias no grafo e regularização $L_2$.

### 5.3 Cenários semissupervisionados

Sobre as 2.620 amostras de treino, foram simuladas quatro frações de dados rotulados com amostragem estratificada por classe:

- **5% rotulados:** 131 rotulados (80 classe 0, 51 classe 1) e 2.489 não rotulados;
- **10% rotulados:** 262 rotulados (160 classe 0, 102 classe 1) e 2.358 não rotulados;
- **20% rotulados:** 524 rotulados (320 classe 0, 204 classe 1) e 2.096 não rotulados;
- **40% rotulados:** 1.048 rotulados (639 classe 0, 409 classe 1) e 1.572 não rotulados.

Os exemplos sem rótulo receberam o valor `-1`. Cada cenário foi repetido com cinco sementes (`42, 101, 202, 303, 404`), fornecendo exatamente a mesma máscara de rótulos aos três métodos em cada repetição. No total, foram executadas $4 \times 5 \times 3 = 60$ avaliações.

### 5.4 Configuração dos modelos

- **Baseline:** `LogisticRegression(max_iter=1000, solver="lbfgs")`, treinado apenas em `X_train[labeled_mask]`.
- **Self-Training:** `SelfTrainingClassifier(estimator=LogisticRegression(max_iter=1000, solver="lbfgs"), threshold=0.75, max_iter=10)`.
- **Label Spreading:** `LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.8, max_iter=50)`. A opção pelo grafo $k$-NN em vez do kernel RBF padrão busca preservar vizinhanças locais esparsas em 9 dimensões contínuas, evitando que distâncias globais causem difusão excessiva da classe majoritária.

Todos os hiperparâmetros foram definidos previamente e mantidos fixos nas 60 execuções, sem ajuste usando o conjunto de teste.

### 5.5 Ambiente de execução

Os scripts, o notebook e os testes foram executados em Python 3.9 com `numpy 2.0.2`, `pandas 2.3.3`, `scipy 1.13.1` e `scikit-learn 1.6.1`, reproduzindo exatamente os mesmos resultados obtidos anteriormente em Python 3.13 / `scikit-learn 1.9.0`. As dependências mínimas estão registradas em `requirements.txt`.

## 6. Resultados experimentais

A tabela abaixo resume a média e o desvio-padrão das métricas nas cinco sementes para cada método e proporção de rótulos:

| Método | Rótulos | Macro-F1 | Acurácia balanceada | Acurácia | Pseudorrótulos adicionados |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Regressão Logística) | 5% | $0{,}4681 \pm 0{,}0315$ | $0{,}5097 \pm 0{,}0223$ | $0{,}5890 \pm 0{,}0262$ | 0,0 |
| Baseline (Regressão Logística) | 10% | $0{,}4418 \pm 0{,}0433$ | $0{,}5123 \pm 0{,}0139$ | $0{,}6055 \pm 0{,}0066$ | 0,0 |
| Baseline (Regressão Logística) | 20% | $0{,}4214 \pm 0{,}0267$ | $0{,}5119 \pm 0{,}0104$ | $0{,}6134 \pm 0{,}0072$ | 0,0 |
| Baseline (Regressão Logística) | 40% | $0{,}4045 \pm 0{,}0251$ | $0{,}5081 \pm 0{,}0087$ | $0{,}6134 \pm 0{,}0049$ | 0,0 |
| Self-Training (Regressão Logística) | 5% | $0{,}4615 \pm 0{,}0169$ | $0{,}5042 \pm 0{,}0151$ | $0{,}5826 \pm 0{,}0293$ | $2.255{,}8 \pm 64{,}4$ |
| Self-Training (Regressão Logística) | 10% | $0{,}4433 \pm 0{,}0273$ | $0{,}5067 \pm 0{,}0194$ | $0{,}5976 \pm 0{,}0218$ | $2.082{,}4 \pm 75{,}3$ |
| Self-Training (Regressão Logística) | 20% | $0{,}4081 \pm 0{,}0178$ | $0{,}5069 \pm 0{,}0053$ | $0{,}6107 \pm 0{,}0092$ | $1.388{,}2 \pm 817{,}7$ |
| Self-Training (Regressão Logística) | 40% | $0{,}4260 \pm 0{,}0515$ | $0{,}5136 \pm 0{,}0155$ | $0{,}6128 \pm 0{,}0084$ | $221{,}2 \pm 316{,}3$ |
| Label Spreading ($k$-NN, $k=7$) | 5% | $\mathbf{0{,}4833 \pm 0{,}0246}$ | $0{,}5047 \pm 0{,}0188$ | $0{,}5668 \pm 0{,}0219$ | — |
| Label Spreading ($k$-NN, $k=7$) | 10% | $\mathbf{0{,}4860 \pm 0{,}0277}$ | $\mathbf{0{,}5174 \pm 0{,}0095}$ | $0{,}5893 \pm 0{,}0077$ | — |
| Label Spreading ($k$-NN, $k=7$) | 20% | $\mathbf{0{,}5149 \pm 0{,}0117}$ | $\mathbf{0{,}5370 \pm 0{,}0100}$ | $0{,}6064 \pm 0{,}0112$ | — |
| Label Spreading ($k$-NN, $k=7$) | 40% | $\mathbf{0{,}5092 \pm 0{,}0187}$ | $\mathbf{0{,}5372 \pm 0{,}0181}$ | $0{,}6116 \pm 0{,}0201$ | — |

### 6.1 Comparações pareadas em Macro-F1

Como os três métodos compartilharam exatamente as mesmas amostras rotuladas em cada semente, foi calculada a diferença pareada de Macro-F1 em relação ao baseline. A tabela apresenta a diferença média, o intervalo de confiança t de 95% (4 graus de liberdade), o placar de vitórias e o p-valor exato bicaudal do teste de sinais:

| Comparação | Rótulos | Diferença média | IC 95% | Vitórias vs. baseline | p (teste de sinais) |
|---|---:|---:|---:|---:|---:|
| Self-Training vs. Baseline | 5% | -0,0066 | [-0,0534; 0,0403] | 2/5 | 1,0000 |
| Label Spreading vs. Baseline | 5% | 0,0152 | [-0,0385; 0,0690] | 3/5 | 1,0000 |
| Self-Training vs. Baseline | 10% | 0,0015 | [-0,0477; 0,0506] | 2/5 | 1,0000 |
| Label Spreading vs. Baseline | 10% | 0,0441 | [-0,0384; 0,1267] | 3/5 | 1,0000 |
| Self-Training vs. Baseline | 20% | -0,0133 | [-0,0643; 0,0378] | 2/5 | 1,0000 |
| Label Spreading vs. Baseline | 20% | 0,0935 | [0,0566; 0,1304] | 5/5 | 0,0625 |
| Self-Training vs. Baseline | 40% | 0,0215 | [-0,0167; 0,0597] | 2/5 (3 empates) | 0,5000 |
| Label Spreading vs. Baseline | 40% | 0,1047 | [0,0663; 0,1430] | 5/5 | 0,0625 |

O Label Spreading superou o baseline nas cinco repetições dos cenários de 20% e 40%, com intervalos de confiança inteiramente acima de zero. No entanto, com cinco pares, o menor p-valor possível no teste de sinais bicaudal é $2 \times 0{,}5^5 = 0{,}0625$. Assim, os resultados apontam uma vantagem prática consistente nesses dois cenários, mas não permitem declarar significância estatística ao nível de 5%. No caso do Self-Training a 40%, houve três empates exatos (sementes 101, 303 e 404) porque nenhum exemplo não rotulado atingiu o limiar de 0,75, deixando o modelo idêntico ao baseline.

## 7. Análise visual dos resultados

### 7.1 Evolução do Macro-F1

![Macro-F1 por proporção de dados rotulados](figures/experiment_macro_f1_vs_labeled_ratio.png)

O gráfico mostra dois comportamentos opostos conforme aumenta a fração de rótulos:

- O **Label Spreading** cresce de $0{,}4833$ (5%) até $0{,}5149$ (20%) e se mantém próximo em 40% ($0{,}5092$). Em 20%, além da maior média, apresentou o menor desvio-padrão do experimento ($\pm 0{,}0117$).
- O **Baseline** cai continuamente de $0{,}4681$ (5%) para $0{,}4045$ (40%). O **Self-Training** acompanha essa queda até 20% ($0{,}4081$) e sobe ligeiramente em 40% ($0{,}4260$), porém com alta dispersão entre sementes ($\pm 0{,}0515$).

### 7.2 Evolução da acurácia balanceada

![Acurácia balanceada por proporção de dados rotulados](figures/experiment_balanced_accuracy_vs_labeled_ratio.png)

Em 5%, todos os métodos ficam próximos de $0{,}505$–$0{,}510$. A partir de 10%, o Label Spreading se distancia dos modelos lineares, atingindo $0{,}5370$ em 20% e $0{,}5372$ em 40%. Já o Baseline e o Self-Training permanecem estacionados em torno de $0{,}51$, próximos do desempenho esperado de um classificador aleatório.

### 7.3 Matrizes de confusão nos extremos (5% e 40%)

#### Cenário com 5% de rótulos (semente 42)

![Matrizes de confusão - 5%](figures/confusion_matrices_5_percent.png)

Com 131 exemplos rotulados no treino:

- **Baseline:** 34 verdadeiros positivos na classe 1 (revocação de 13,3%) e 222 falsos negativos.
- **Self-Training:** resultado muito próximo ao baseline, com 30 verdadeiros positivos e 226 falsos negativos.
- **Label Spreading:** 46 verdadeiros positivos na classe 1 (revocação de 18,0%), com maior número de falsos positivos (63), porém melhor equilíbrio entre as classes.

#### Cenário com 40% de rótulos (semente 42)

![Matrizes de confusão - 40%](figures/confusion_matrices_40_percent.png)

Com 1.048 exemplos rotulados no treino:

- **Baseline:** previu a classe 1 apenas 19 vezes entre as 656 amostras de teste, acertando 10 (revocação de 3,9% na classe potável). Na semente 101, o colapso foi total: 0 previsões para a classe 1.
- **Self-Training:** manteve 38 verdadeiros positivos na semente 42, mas nas sementes 101, 303 e 404 não incorporou pseudorrótulos e repetiu exatamente as previsões do baseline (incluindo o colapso total na semente 101).
- **Label Spreading:** identificou 44 verdadeiros positivos na semente 42 (e entre 44 e 55 verdadeiros positivos ao longo das cinco sementes em 40%), evitando o colapso para a classe majoritária.

### 7.4 Volume de pseudorrótulos no Self-Training

![Pseudorrótulos incorporados no Self-Training](figures/pseudolabels_added_evolution.png)

- Em **5% de rótulos**, o Self-Training incorporou em média **2.255,8** exemplos não rotulados (90,6% dos 2.489 disponíveis). Com poucas amostras rotuladas, a regressão logística produziu probabilidades extremas e aceitou quase toda a base não rotulada ao longo das 10 iterações.
- Em **20%**, a dispersão aumentou bastante ($1.388{,}2 \pm 817{,}7$), variando de apenas 1 pseudorrótulo (semente 303) a 2.002 (semente 202).
- Em **40%**, com estimativas de probabilidade mais conservadoras, a média caiu para **221,2** ($\pm 316{,}3$), com zero pseudorrótulos adicionados em três das cinco sementes.

## 8. Discussão

### 8.1 Por que o Label Spreading teve melhor desempenho

A matriz de correlação indicou que os atributos físico-químicos não apresentam separação linear clara em relação à potabilidade. Por construir um grafo $k$-NN local ($k=7$), o Label Spreading consegue explorar vizinhanças não lineares no espaço padronizado $\mathbb{R}^9$. Além disso, o parâmetro $\alpha = 0{,}8$ suaviza os rótulos no grafo sem impor uma fronteira global linear, permitindo preservar regiões locais associadas à classe minoritária.

### 8.2 Queda do Macro-F1 no baseline com mais rótulos

Um ponto importante do experimento foi a queda do Macro-F1 da Regressão Logística à medida que mais rótulos foram fornecidos (de $0{,}4681$ em 5% para $0{,}4045$ em 40%), enquanto sua acurácia subiu de $58{,}90\%$ para $61{,}34\%$.

Com poucos rótulos (5%), a variância dos coeficientes estimados faz o hiperplano cortar regiões onde parte das amostras é classificada como potável. Quando o volume de treino aumenta (40%), o ajuste da entropia cruzada sob forte sobreposição das classes aproxima as probabilidades estimadas da proporção *a priori* (~61% classe 0), deslocando quase todas as previsões para a classe majoritária. A acurácia acompanha a proporção da classe 0, mas a revocação da classe 1 cai drasticamente. Esse comportamento reforça por que a acurácia simples mascara a perda de qualidade do classificador.

### 8.3 Limitações observadas no Self-Training

O Self-Training depende diretamente da qualidade e da calibração do classificador-base. Como a Regressão Logística já apresentava baixa capacidade de separação linear e viés para a classe 0, aceitar mais de 2.000 pseudorrótulos nos cenários de 5% e 10% apenas reforçou previsões enviesadas (*confirmation bias*). Em 40%, quando o modelo base ficou mais conservador, o limiar fixo de 0,75 passou a rejeitar quase todos os exemplos não rotulados, tornando o método equivalente ao baseline na maioria das sementes.

## 9. Limitações do estudo

1. **Escalabilidade do Label Spreading:** a construção do grafo e a propagação envolvem estruturas que crescem rapidamente com o número de amostras. Para $N = 2.620$ o custo foi baixo, mas bases muito maiores exigiriam aproximações esparsas ou métodos baseados em âncoras.
2. **Escolha do classificador-base linear:** usar Regressão Logística permitiu uma comparação controlada entre Baseline e Self-Training, mas penalizou ambos pela natureza não linear do problema. Avaliar o Self-Training com um estimador não linear (como Random Forest ou MLP) ou com balanceamento de classes (`class_weight="balanced"`) seria uma extensão natural.
3. **Imputação univariada e número de sementes:** a mediana é simples e segura contra vazamento, mas desconsidera relações entre atributos que poderiam ser exploradas por imputação multivariada (como `IterativeImputer`). Além disso, aumentar o número de repetições (por exemplo, para 10 ou 20 sementes) aumentaria o poder estatístico das comparações pareadas.

## 10. Conclusão

Retomando a pergunta de pesquisa — *como a quantidade de exemplos rotulados influencia o desempenho de diferentes técnicas semissupervisionadas na classificação da potabilidade da água?* — os experimentos permitem concluir:

1. **Label Spreading:** o aumento de exemplos rotulados teve efeito positivo entre 5% e 20%, elevando o Macro-F1 médio de $0{,}4833$ para $0{,}5149$ e a acurácia balanceada de $0{,}5047$ para $0{,}5370$, com estabilidade em 40% ($0{,}5092$ e $0{,}5372$). Em 20% e 40%, venceu o baseline nas cinco repetições, indicando vantagem prática consistente, ainda que o número reduzido de sementes limite o teste de sinais a $p = 0{,}0625$.
2. **Baseline e Self-Training (Regressão Logística):** fornecer mais rótulos não melhorou o equilíbrio entre classes; pelo contrário, aumentou a tendência de prever quase exclusivamente a classe majoritária, reduzindo o Macro-F1 do baseline de $0{,}4681$ para $0{,}4045$. Com poucos rótulos (5% e 10%), o Self-Training absorveu mais de 2.000 pseudorrótulos sem melhorar o desempenho.
3. **Síntese prática:** para o dataset *Water Potability*, caracterizado por sobreposição elevada e ausência de correlações lineares simples, o método baseado em grafos (**Label Spreading** com $k$-NN) aproveitou melhor os dados não rotulados do que o *wrapper* linear (**Self-Training**), especialmente a partir de 20% de exemplos rotulados.

## 11. Referências

1. Chapelle, O., Schölkopf, B., & Zien, A. (Eds.). (2006). *Semi-Supervised Learning*. Cambridge: MIT Press.
2. Zhou, D., Bousquet, O., Lal, T. N., Weston, J., & Schölkopf, B. (2004). Learning with local and global consistency. *Advances in Neural Information Processing Systems (NeurIPS)*, 16, 321–328.
3. Zhu, X., & Ghahramani, Z. (2002). Learning from labeled and unlabeled data with label propagation. *Technical Report CMU-CALD-02-107*, Carnegie Mellon University.
4. Triguero, I., García, S., & Herrera, F. (2015). Self-labeled techniques for semi-supervised learning: taxonomy, software and empirical study. *Knowledge and Information Systems*, 42(2), 245–284.
5. Yarowsky, D. (1995). Unsupervised word sense disambiguation rivaling supervised methods. *Proceedings of the 33rd Annual Meeting of the Association for Computational Linguistics (ACL)*, 189–196.
6. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
7. World Health Organization (WHO). (2017). *Guidelines for drinking-water quality: fourth edition incorporating the first addendum*. Geneva: World Health Organization.
8. Kadiwal, A. (2021). *Water Potability Dataset: Air & Water Quality Analysis*. Kaggle. Disponível em: https://www.kaggle.com/datasets/adityakadiwal/water-potability.
