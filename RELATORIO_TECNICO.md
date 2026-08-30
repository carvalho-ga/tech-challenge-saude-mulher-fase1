# Relatório Técnico — Classificação de risco em mamografia

- **Curso:** IA para Devs — Tech Challenge, Fase 1
- **Aluno:** Gabriel Carvalho
- **Repositório:** https://github.com/carvalho-ga/tech-challenge-saude-mulher-fase1
- **Data:** 30/08/2026

## 1. Problema

O desafio pede a base de um sistema de IA capaz de analisar dados médicos e identificar
padrões de risco em saúde da mulher. O recorte que escolhi foi a classificação de lesões
mamográficas em benignas ou malignas.

Em uma rede com alto volume de exames, o gargalo não é só diagnosticar, é decidir a
ordem da fila. Um classificador que sinaliza os exames com maior probabilidade de
malignidade permite que esses casos cheguem antes ao especialista e à indicação de
biópsia. A decisão final continua sendo do médico; o modelo entra como filtro de
prioridade.

## 2. Dataset

Usei a base **Mammographic Mass**, do UCI Machine Learning Repository, com 961 exames
coletados no Instituto de Radiologia da Universidade de Erlangen-Nuremberg. Cada
registro tem cinco atributos e a severidade confirmada por biópsia, que é a variável
alvo (`Severity`: 1 maligno, 0 benigno).

Escolhi essa base por três motivos: é pública e reproduzível, trata de um problema real
de saúde feminina, e os atributos são os mesmos que o radiologista usa no laudo
(BI-RADS, forma, margem, densidade e idade). Isso importa porque permite conferir se o
que o modelo aprendeu faz sentido clínico, em vez de aceitar o número da métrica e
seguir adiante.

## 3. Análise exploratória

### 3.1 Distribuição das classes

São 516 casos benignos (53,7%) e 445 malignos (46,3%). A base é praticamente
balanceada, o que dispensa reamostragem ou pesos por classe e deixa a accuracy
minimamente interpretável — o que não acontece em bases médicas típicas, onde a classe
positiva costuma ser rara.

### 3.2 Valores ausentes

| Atributo | Ausentes | % |
| --- | --- | --- |
| `Density` | 76 | 7,9% |
| `Margin` | 48 | 5,0% |
| `Shape` | 31 | 3,2% |
| `Age` | 5 | 0,5% |
| `BI-RADS` | 3 | 0,3% |

Os ausentes vêm marcados como `?` no arquivo original. Nenhum atributo passa de 8%, e
descartar as linhas incompletas custaria cerca de 13% da base, então optei por imputação.

### 3.3 Valor inconsistente no BI-RADS

A escala BI-RADS vai de 0 a 6, mas a base tem um registro com valor 55, claramente erro
de digitação. Esse único registro distorcia toda a leitura do atributo: a estatística
descritiva acusava média 4,35 com desvio 1,78 e máximo 55, e a correlação entre BI-RADS
e severidade ficava em **0,23**.

Tratando o 55 como ausente, o atributo passa a ter média 4,30 com desvio 0,71, e a
correlação com a severidade sobe para **0,50**. Ou seja, um registro em 961 estava
escondendo a segunda variável mais informativa da base. Foi o achado mais concreto da
exploração e a razão de a limpeza de inconsistentes ter virado uma etapa explícita do
pipeline (`data.py:clean_inconsistent_values`).

### 3.4 Correlações

Correlação de Pearson com `Severity`, após a limpeza:

| Atributo | Correlação |
| --- | --- |
| `Margin` | 0,57 |
| `Shape` | 0,56 |
| `BI-RADS` | 0,50 |
| `Age` | 0,43 |
| `Density` | 0,06 |

Três leituras importam aqui:

**Margem e forma são os sinais mais fortes.** Faz sentido clínico: lesões malignas
tendem a ser irregulares e espiculadas, benignas tendem a ser ovais e circunscritas. A
distribuição por classe confirma — os valores altos de `Shape` e `Margin` concentram-se
nos casos malignos.

**`Shape` e `Margin` têm correlação de 0,74 entre si.** São aspectos da mesma
característica morfológica, então há colinearidade. Isso não prejudica a previsão, mas
significa que os coeficientes de cada uma isoladamente devem ser lidos com reserva: elas
dividem o mesmo sinal.

**`Density` é praticamente inútil.** Correlação de 0,06 com o alvo, 90% dos registros
preenchidos com o mesmo valor e a maior taxa de ausentes. É o atributo que menos contribui, o que se
confirma depois na importância por permutação.

Idade com 0,43 também é consistente com a literatura: o risco de câncer de mama cresce
com a idade.

## 4. Pré-processamento

O pipeline é montado com `Pipeline` e `ColumnTransformer` do scikit-learn, e todo o
ajuste acontece dentro dele. Isso garante que mediana, moda e escala sejam calculadas
apenas com os dados de treino e depois aplicadas ao teste, sem vazamento.

- **Marcação de nulos:** `?` vira `NaN` e as colunas são convertidas para numérico.
- **Correção de inconsistentes:** valores de `BI-RADS` fora de 0–6 viram nulos e são
  tratados pelo mesmo imputador.
- **Separação treino/teste:** 80/20 estratificado (768 e 193 registros), preservando a
  proporção das classes.
- **Idade:** imputação pela mediana e padronização, porque regressão logística e KNN são
  sensíveis à escala.
- **Demais atributos:** imputação pela moda e `OneHotEncoder`. Tratei `BI-RADS`,
  `Shape`, `Margin` e `Density` como categóricos, não como numéricos, porque são escalas
  ordinais curtas em que a distância entre níveis não é uniforme — o salto de BI-RADS 4
  para 5 não vale o mesmo que de 2 para 3.

## 5. Modelos

Treinei três modelos, cada um com sua própria instância do pré-processador:

**Regressão logística** como baseline interpretável. Os coeficientes dizem diretamente o
peso de cada atributo, o que é essencial em um contexto em que o médico precisa entender
por que o caso foi sinalizado.

**Random forest** para capturar interações não lineares entre os atributos e por
oferecer importância de variáveis nativamente.

**KNN** como abordagem por similaridade, que funciona bem quando casos parecidos tendem
a ter o mesmo desfecho — a intuição de "esse exame se parece com aqueles outros".

### 5.1 Critério de seleção

O modelo é escolhido por validação cruzada estratificada de 5 folds **no conjunto de
treino**, e só depois avaliado no teste. Essa separação importa: escolher o modelo
olhando o resultado do teste transformaria a métrica final em uma estimativa otimista,
já que o teste teria participado da decisão.

A métrica de seleção é o **F2 da classe maligna**, que pondera o recall com o dobro do
peso da precisão. A escolha resolve um problema concreto: se eu selecionasse só por
recall, um modelo que classificasse todos os exames como malignos venceria com recall
1,0 e seria inútil. O F2 mantém a prioridade de não perder casos malignos, que é o custo
mais alto do problema, mas ainda penaliza o excesso de falsos positivos.

## 6. Resultados

| Modelo | F2 (CV, treino) | Accuracy | Recall maligno | F1 maligno |
| --- | --- | --- | --- | --- |
| **Regressão logística** | **0,792** | 0,845 | 0,854 | 0,835 |
| KNN | 0,771 | 0,813 | 0,876 | 0,813 |
| Random forest | 0,766 | 0,798 | 0,876 | 0,800 |

Relatório de classificação do modelo selecionado, no conjunto de teste:

```
              precision    recall  f1-score   support

      benign       0.87      0.84      0.85       104
   malignant       0.82      0.85      0.84        89

    accuracy                           0.84       193
```

Matriz de confusão:

| | Previsto maligno | Previsto benigno |
| --- | --- | --- |
| **Real maligno** | 76 | 13 |
| **Real benigno** | 17 | 87 |

### 6.1 Interpretação

A regressão logística vence, e o resultado é interessante porque **o modelo mais simples
foi o melhor**. KNN e random forest alcançam recall maior (0,876 contra 0,854), mas
pagam caro em precisão: erram mais casos benignos e ficam abaixo em accuracy e F1. Com
cinco atributos categóricos de escala curta, não há complexidade suficiente para que
modelos não lineares compensem — a fronteira entre benigno e maligno é essencialmente
linear nesse espaço.

O trade-off central está nos 13 falsos negativos: 13 lesões malignas em 89 que o modelo
classificaria como benignas. Em um cenário de triagem isso não significa 13 diagnósticos
perdidos, porque o exame continua passando pelo radiologista; significa 13 casos que não
seriam priorizados. Os 17 falsos positivos custam revisão desnecessária, um custo
operacional bem menor. É por isso que o recall da classe maligna é a métrica que eu
acompanharia em produção, e não a accuracy.

### 6.2 Explicabilidade

**Importância por permutação** (impacto na queda do recall ao embaralhar o atributo):

| Atributo | Importância |
| --- | --- |
| `BI-RADS` | 0,113 |
| `Margin` | 0,034 |
| `Shape` | 0,031 |
| `Age` | 0,021 |
| `Density` | -0,004 |

O `BI-RADS` domina, com impacto três vezes maior que o segundo colocado. `Density` tem
importância negativa, ou seja, embaralhar seus valores melhora ligeiramente o resultado —
o atributo é ruído e poderia sair do modelo.

**Coeficientes da regressão logística** (maiores em módulo):

| Atributo | Coeficiente |
| --- | --- |
| `BI-RADS = 5` | +1,67 |
| `Margin = 1` | -0,84 |
| `BI-RADS = 2` | -0,80 |
| `BI-RADS = 3` | -0,79 |
| `BI-RADS = 6` | +0,78 |
| `Shape = 4` | +0,62 |
| `Age` | +0,60 |

A direção dos pesos bate com a prática clínica: BI-RADS 5 e 6 empurram para maligno,
BI-RADS 2 e 3 empurram para benigno, margem circunscrita (`Margin = 1`) é o sinal
protetor mais forte, forma irregular (`Shape = 4`) e idade maior aumentam o risco. O
modelo não aprendeu nenhum atalho estranho.

O gráfico SHAP (`reports/figures/shap_summary.png`) confirma a mesma hierarquia caso a
caso: `BI-RADS = 5` é o que mais desloca previsões individuais para maligno, seguido de
idade, margem e forma.

### 6.3 A ressalva sobre o BI-RADS

O atributo mais importante do modelo é justamente uma avaliação que o radiologista já
fez. O BI-RADS é a conclusão do laudo, não uma medida bruta do exame. Isso significa que
uma parte relevante do desempenho vem de reproduzir um julgamento humano prévio, e não
de extrair informação nova da imagem.

Isso não invalida o uso em triagem — o BI-RADS está disponível no momento em que a fila é
formada, então usá-lo é legítimo. Mas limita a promessa da solução: o modelo não
substitui a leitura do exame, ele organiza e prioriza laudos já emitidos. Um próximo
passo natural seria treinar uma variante sem o BI-RADS, para medir quanto do
desempenho vem dos atributos morfológicos sozinhos.

## 7. O modelo pode ser usado na prática?

Como apoio à triagem, sim, com condições. O uso adequado é ordenar a fila de revisão:
exames com alta probabilidade de malignidade sobem na lista e chegam antes ao
especialista. Nesse desenho, um falso positivo custa apenas uma revisão antecipada, e o
médico mantém a palavra final em todos os casos.

O que o modelo **não** pode fazer é dispensar exames. Com 13 falsos negativos em 89
casos malignos, usar a saída "benigno" para arquivar um exame sem revisão humana seria
inaceitável. A saída útil é a probabilidade, como um sinal de prioridade, não um rótulo
binário que encerra o atendimento.

Para chegar a uso real ainda faltam: validação prospectiva com dados da própria
instituição, avaliação por subgrupos de idade e densidade mamária para checar viés,
calibração das probabilidades, monitoramento de desempenho ao longo do tempo e um
registro auditável de cada previsão.

## 8. Limitações

- 961 registros e cinco atributos: base pequena e de baixa dimensionalidade.
- Dados de uma única instituição, coletados entre 2003 e 2006.
- Atributos derivados da leitura humana do exame, não da imagem bruta.
- Sem busca de hiperparâmetros — `k = 7` e 300 árvores foram escolhas fixas.
- Sem calibração de probabilidades nem ajuste do limiar de decisão, que seria o caminho
  mais direto para elevar o recall sem trocar de modelo.
- Sem validação clínica.

## 9. Conclusão

O projeto entrega um pipeline completo e reproduzível, do dado bruto à explicação da
previsão. A regressão logística atingiu 84,5% de accuracy e 85,4% de recall na classe
maligna, com comportamento coerente com o conhecimento clínico da área.

Os dois pontos que mais agregaram não foram a modelagem em si: a correção de um único
valor inconsistente de BI-RADS, que dobrou a correlação do atributo com o alvo, e a
troca do critério de seleção para validação cruzada com F2, que evitou escolher um
modelo com base no conjunto de teste. Nos dois casos, o ganho veio de olhar o dado e o
processo com atenção, e não de usar um algoritmo mais sofisticado.
