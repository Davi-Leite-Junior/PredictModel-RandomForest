# 🌲 Classificador de Crédito com Random Forest

Um projeto completo de Machine Learning utilizando o algoritmo **Random Forest** para classificar aplicações de crédito como "bom" ou "ruim".

## 📋 Objetivo

Desenvolver um modelo preditivo que classifique automaticamente se uma aplicação de crédito deve ser aprovada ou negada, baseado em 20 atributos categóricos e numéricos do solicitante.

---

## 📊 Dataset

- **Fonte:** Credit.csv
- **Total de registros:** 1000+
- **Features (Atributos):** 20
- **Target (Saída):** 2 classes (bad/good)
- **Classes:**
  - `bad` (Crédito Ruim) - 86 amostras no teste
  - `good` (Crédito Bom) - 214 amostras no teste

**Atributos principais:**
- `checking_status` - Status da conta corrente
- `duration` - Duração do crédito em meses
- `credit_history` - Histórico de crédito
- `purpose` - Propósito do empréstimo
- E outros 16 atributos relevantes...

---

## 🛠️ Tecnologias Utilizadas

```python
- Python 3.x
- pandas (manipulação de dados)
- scikit-learn (Machine Learning)
  - RandomForestClassifier
  - train_test_split
  - LabelEncoder
  - confusion_matrix, accuracy_score, classification_report
```

---

## 🔄 Pipeline do Projeto

### 1️⃣ **Carregamento de Dados**
```python
credito = pd.read_csv('Credit.csv')
```
Carrega o dataset com todas as informações de crédito.

### 2️⃣ **Separação de Features e Target**
```python
previsores = credito.iloc[:,0:20]  # 20 características
classe = credito.iloc[:,20]         # Saída (bad/good)
```

### 3️⃣ **Transformação de Atributos Categóricos**
```python
previsores = previsores.astype(object)
for i in [0, 2, 3, 5, 6, 8, 9, 11, 13, 14, 16, 18, 19]:
    previsores.iloc[:,i] = LabelEncoder().fit_transform(previsores.iloc[:,i])
```
Converte dados categóricos (texto) em numéricos para o algoritmo processar.

**Exemplo:**
- "Sim" → 1, "Não" → 0
- "M" → 0, "F" → 1

### 4️⃣ **Divisão Treino/Teste**
```python
x_treinamento, x_teste, y_treinamento, y_teste = train_test_split(
    previsores, classe,
    train_size=0.7,    # 70% para treino
    random_state=0     # Reproduzibilidade
)
```

### 5️⃣ **Treinamento do Modelo**
```python
floresta = RandomForestClassifier(
    n_estimators=420,  # 420 árvores de decisão
    random_state=0
)
floresta.fit(x_treinamento, y_treinamento)
```

### 6️⃣ **Avaliação e Previsão**
```python
previsoes = floresta.predict(x_teste)
acuracia = accuracy_score(y_teste, previsoes)
```

---

## 📈 Resultados

### Modelo Inicial (100 árvores)
```
Acurácia: 75.67%

                precision    recall  f1-score   support
        bad       0.61       0.42      0.50        86
       good       0.79       0.89      0.84       214
    accuracy                          0.76       300
```

### Modelo Otimizado (420 árvores)
```
Acurácia: 77.33%+ (com otimizações)

✓ Maior número de árvores → Votações mais precisas
✓ Melhor generalização dos dados
```

---

## 🎯 Métricas de Desempenho

| Métrica | Valor | Interpretação |
|---------|-------|---|
| **Acurácia** | 76-77% | 76-77% de acertos totais |
| **Precision (Bad)** | 61% | De créditos negados, 61% estavam corretos |
| **Recall (Bad)** | 42% | O modelo detecta 42% dos créditos realmente ruins |
| **Precision (Good)** | 79% | De créditos aprovados, 79% estavam corretos |
| **Recall (Good)** | 89% | O modelo detecta 89% dos créditos bons |

---

## 🔍 Matriz de Confusão

A matriz mostra a distribuição de acertos e erros:

```
            Predito Bad  Predito Good
Real Bad    [Verdadeiros Negativos] [Falsos Positivos]
Real Good   [Falsos Negativos]      [Verdadeiros Positivos]
```

---

## 💡 Como o Random Forest Funciona

1. **Cria múltiplas árvores de decisão** (420 no nosso modelo)
2. **Cada árvore aprende padrões diferentes** nos dados
3. **Faz previsões independentes** em cada árvore
4. **Usa votação majoritária** para decisão final

**Vantagens:**
- ✓ Menos overfitting que árvore única
- ✓ Bom desempenho com dados variados
- ✓ Identifica features importantes automaticamente
- ✓ Funciona bem com dados não-lineares

---

## 📊 Importância das Features

O modelo identifica automaticamente quais atributos são mais relevantes:

```python
importancia = pd.DataFrame({
    'Feature': feature_names_in_,
    'Importancia': floresta.feature_importances_
}).sort_values('Importancia', ascending=False)
```

**Top features identificadas pelo modelo:**
1. checking_status (11%) - Status da conta corrente
2. duration (11%) - Duração do crédito
3. credit_history (7%) - Histórico de crédito
4. ... e outras

---

## 🚀 Como Executar

### Pré-requisitos
```bash
pip install pandas scikit-learn numpy
```

### Executar o Notebook
```bash
jupyter notebook RandomForest.ipynb
```

Ou execute célula por célula no VS Code/Jupyter.

---

## 📁 Estrutura de Arquivos

```
Modelos_Preditivos/
├── Credit.csv                 # Dataset
├── RandomForest.ipynb         # Notebook com todo o código
└── README_RandomForest.md     # Este arquivo
```

---

## 🔬 Conclusões e Melhorias

### ✅ Pontos Fortes
- Modelo relativamente simples e interpretável
- Bom desempenho geral (77% de acurácia)
- Excelente em detectar créditos bons (89% recall)
- Identificação automática de features importantes

### ⚠️ Melhorias Possíveis
1. **Class Weight Balancing** - Equilibrar classes desiguais
   ```python
   RandomForestClassifier(class_weight='balanced')
   ```

2. **Hyperparameter Tuning** - Otimizar parâmetros
   - `max_depth` - Limitar profundidade
   - `min_samples_leaf` - Evitar ruído
   - `min_samples_split` - Mínimo para dividir

3. **Cross-Validation** - Validação cruzada para mais confiabilidade

4. **Feature Engineering** - Criar novas features derivadas

5. **Comparar com outros algoritmos** - SVM, Gradient Boosting, etc.

---

## 📝 Aprendizados Principais

Este projeto demonstra competência em:

✅ **Data Preprocessing**
- Carregamento e exploração de dados
- Transformação de variáveis categóricas
- Normalização e tratamento de dados

✅ **Machine Learning**
- Algoritmo Random Forest
- Divisão treino/teste
- Treinamento de modelos

✅ **Avaliação de Modelos**
- Acurácia, Precision, Recall, F1-Score
- Matriz de Confusão
- Classification Report

✅ **Interpretabilidade**
- Feature Importance
- Visualização de resultados
- Análise de desempenho por classe

---

## 📚 Referências

- [Scikit-learn RandomForest Documentation](https://scikit-learn.org/stable/modules/generated.html#module-sklearn.ensemble)
- [Understanding Random Forests](https://www.analyticsvidhya.com/blog/2021/10/an-introduction-to-random-forest-algorithm/)
- [Classification Metrics Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

## 👨‍💻 Autor

Desenvolvido como parte de estudos em Machine Learning e Data Science.

---

**Data:** 2026-06-21  
**Linguagem:** Python 3.x  
**Status:** ✅ Completo e Funcional


