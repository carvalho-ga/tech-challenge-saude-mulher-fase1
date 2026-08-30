# Classificação de risco em mamografia

Solução de Machine Learning para apoio ao diagnóstico de câncer de mama, desenvolvida
para o Tech Challenge da Fase 1. O modelo classifica lesões mamográficas como benignas
ou malignas a partir de dados estruturados de laudo, com o objetivo de apoiar a triagem
e a priorização de casos — nunca de substituir a decisão médica.

## O problema

Redes de atendimento à mulher precisam identificar rapidamente os casos de maior risco
em um volume crescente de exames. A classificação automática de lesões mamográficas
ajuda a priorizar quem precisa de investigação imediata, reduzindo o tempo até a
indicação de biópsia.

Como errar para menos é mais grave do que errar para mais nesse contexto, todo o projeto
é orientado a não perder casos malignos, mesmo ao custo de algumas revisões
desnecessárias.

## Dataset

**Mammographic Mass**, do UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/161/mammographic+mass).

São 961 exames com cinco atributos preditores e a severidade confirmada por biópsia:

| Atributo | Descrição |
| --- | --- |
| `BI-RADS` | Avaliação do radiologista, de 0 a 6 |
| `Age` | Idade da paciente |
| `Shape` | Forma da lesão (redonda, oval, lobular, irregular) |
| `Margin` | Margem da lesão (circunscrita a espiculada) |
| `Density` | Densidade da lesão |
| `Severity` | Alvo: 1 maligno, 0 benigno |

Escolhi essa base por ser pública, por tratar de um problema real de saúde da mulher e
por ter atributos que um radiologista reconhece no dia a dia, o que facilita interpretar
o que o modelo aprendeu. O CSV já está versionado em `data/raw/`; se o arquivo não
existir, o script baixa a base pelo `ucimlrepo`.

## Como executar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/train_womens_health_model.py
```

Também dá para instalar como pacote e usar o comando de linha:

```bash
pip install -e .
womens-health-ai
```

Testes:

```bash
python3 -m unittest discover -s tests
```

## O que o pipeline faz

1. carrega a base e converte `?` em nulos;
2. corrige valores fora da escala BI-RADS;
3. gera estatísticas descritivas, distribuições e matriz de correlação;
4. separa treino e teste de forma estratificada (80/20);
5. imputa ausentes, padroniza a idade e codifica as categóricas com `ColumnTransformer`;
6. treina regressão logística, random forest e KNN;
7. escolhe o modelo por validação cruzada no treino, usando F2 da classe maligna;
8. avalia o escolhido no teste com accuracy, recall e F1;
9. explica as previsões com importância por permutação, coeficientes e SHAP.

## Resultados

Seleção por validação cruzada (5 folds, apenas no treino) e avaliação final no teste:

| Modelo | F2 (CV) | Accuracy | Recall maligno | F1 maligno |
| --- | --- | --- | --- | --- |
| Regressão logística | 0,792 | 0,845 | 0,854 | 0,835 |
| KNN | 0,771 | 0,813 | 0,876 | 0,813 |
| Random forest | 0,766 | 0,798 | 0,876 | 0,800 |

A regressão logística acerta 84,5% dos 193 exames de teste e identifica 76 dos 89 casos
malignos, com 17 falsos positivos. A análise completa está no
[relatório técnico](RELATORIO_TECNICO.md).

## Estrutura

```text
├── data/raw/            CSV da base
├── reports/             tabelas e gráficos gerados pela execução
├── src/womens_health_ai/
│   ├── config.py        caminhos e parâmetros
│   ├── data.py          carga e limpeza
│   ├── modeling.py      pré-processamento, treino e seleção
│   ├── reporting.py     métricas, gráficos e explicabilidade
│   └── pipeline.py      orquestração
└── tests/
```

## Limitações

A base tem menos de mil registros e cinco atributos, todos já derivados da leitura humana
do exame — não são imagens brutas. O `BI-RADS`, atributo mais influente do modelo, é a
própria avaliação do radiologista, então parte do desempenho vem de reproduzir um
julgamento que já foi feito. Antes de qualquer uso real seriam necessários validação
clínica, dados de mais de uma instituição e monitoramento contínuo.
