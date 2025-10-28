# 🧩 Projeto Integrador - Unifacisa  

### **Grupo:**  
**Ramayanna Cunha** e **Rayonnara Cunha**  

---

## 💼 Questão 7 (Intermediário) — Recomendação de Produtos em um Supermercado  

### 🎯 Descrição do Problema  
Você trabalha para um supermercado e deseja implementar um sistema de **recomendação de produtos** baseado no histórico de compras dos clientes.  
O objetivo é identificar **padrões de associação** entre produtos frequentemente comprados juntos, utilizando o algoritmo **Apriori** e métricas como **suporte**, **confiança** e **lift**.

---

### 🧠 **Tarefas:**
- Utilizar um dataset de transações contendo itens comprados em conjunto.  
- Aplicar o algoritmo Apriori para descobrir padrões de associação.  
- Definir regras com base em **suporte**, **confiança** e **lift**.  
- Interpretar os resultados e gerar **recomendações de produtos**.  

---

## 📦 Etapas do Projeto  

### 1️⃣ **Importação das Bibliotecas**

```python
import pandas as pd
import itertools
from sklearn.preprocessing import MultiLabelBinarizer
import matplotlib.pyplot as plt
import seaborn as sns
2️⃣ Carregamento do Dataset
O dataset utilizado é o groceries.csv, contendo transações reais de supermercado.
Cada linha representa uma compra com os itens separados por vírgula.

python
Copiar código
import urllib.request  # para leitura direta da URL

# URL do dataset
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/groceries.csv"

# Leitura linha a linha e conversão para lista
with urllib.request.urlopen(url) as response:
    transactions = [line.decode('utf-8').strip() for line in response]

# Criação do DataFrame
df = pd.DataFrame({'transactions': transactions})
display(df.head())  # Visualização inicial

# Análise da estrutura do dataset
print("Formato do dataset (linhas, colunas):", df.shape)
print("\nColunas disponíveis:\n", df.columns)
print("\nValores nulos por coluna:\n", df.isnull().sum())
3️⃣ Pré-processamento dos Dados
Conversão da coluna transactions em listas de itens e transformação binária (one-hot encoding).

python
Copiar código
# Converter cada transação em uma lista de itens
transactions_list = df['transactions'].apply(lambda x: [it.strip() for it in x.split(',')])
display(transactions_list.head())

# Binarizar os itens (0/1) com MultiLabelBinarizer
mlb = MultiLabelBinarizer()
encoded = mlb.fit_transform(transactions_list)
df_encoded = pd.DataFrame(encoded, columns=mlb.classes_)
df_encoded.head()
4️⃣ Cálculo do Suporte
Função para calcular o suporte de cada conjunto de itens — ou seja, a fração de transações que contêm todos os itens do conjunto.

python
Copiar código
def get_support(itemset, df_bin):
    """
    itemset: lista ou conjunto de itens (ex: ['whole milk','yogurt'])
    df_bin: DataFrame binário com colunas para cada item
    Retorna: suporte (float)
    """
    return df_bin[list(itemset)].all(axis=1).sum() / len(df_bin)
5️⃣ Geração dos Pares de Itens e Filtragem por Suporte Mínimo
python
Copiar código
items = df_encoded.columns.tolist()
item_pairs = list(itertools.combinations(items, 2))

support_values = []
min_support = 0.01  # 1% de suporte mínimo

for pair in item_pairs:
    support = get_support(pair, df_encoded)
    if support >= min_support:
        support_values.append((pair, support))

# DataFrame com os pares e seus suportes
df_support = pd.DataFrame(support_values, columns=['Itens', 'Suporte']).sort_values(by='Suporte', ascending=False)
df_support.head(10)
6️⃣ Cálculo de Confiança e Lift
python
Copiar código
regras = []
min_support_rule = min_support

for (A, B) in item_pairs:
    support_AB = get_support([A, B], df_encoded)
    if support_AB < min_support_rule:
        continue
    support_A = get_support([A], df_encoded)
    support_B = get_support([B], df_encoded)

    if support_A == 0 or support_B == 0:
        continue

    confidence = support_AB / support_A
    lift = confidence / support_B

    regras.append({
        'Antecedente': A,
        'Consequente': B,
        'Suporte': round(support_AB, 4),
        'Confiança': round(confidence, 4),
        'Lift': round(lift, 4)
    })

# DataFrame final com as regras ordenadas por Lift
df_regras = pd.DataFrame(regras).sort_values(by='Lift', ascending=False).reset_index(drop=True)
df_regras.head(20)
7️⃣ 💾 Salvando o Modelo em PKL
Salvamos as regras geradas (df_regras) em um arquivo .pkl, que pode ser reutilizado posteriormente.

python
Copiar código
import pickle

# Caminho do arquivo
modelo_path = "regras_associacao.pkl"

# Salvar o modelo
with open(modelo_path, 'wb') as file:
    pickle.dump(df_regras, file)

print(f"Arquivo '{modelo_path}' salvo com sucesso!")

8️⃣ Visualização e Interpretação dos Resultados
Exibimos as principais regras com maior Lift e Confiança, e visualizamos com um gráfico de barras.

python
Copiar código
# Selecionar top N regras
top_n = 12
top_rules = df_regras.sort_values(by='Lift', ascending=False).head(top_n)

# Mostrar tabela
print("Top", top_n, "regras por Lift:")
display(top_rules)

# Gráfico
plt.figure(figsize=(10, 6))
sns.barplot(x='Lift', y='Antecedente', data=top_rules, hue='Consequente', dodge=False)
plt.title('Top Regras de Associação (ordenadas por Lift)')
plt.xlabel('Lift')
plt.ylabel('Antecedente')
plt.legend(title='Consequente', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# Interpretação textual
print("\nInterpretação rápida:")
for _, row in top_rules.iterrows():
    print(f"- Se um cliente compra '{row['Antecedente']}', há chance de {row['Confiança']*100:.1f}% de também comprar '{row['Consequente']}' (Lift={row['Lift']}).")

print("\nAplicações: promoções combinadas, recomendações no caixa/online e organização de prateleiras.")
📊 Resultados e Interpretação
🔹 Regras de Associação Mais Relevantes:
whole milk → yogurt

rolls/buns → soda

root vegetables → other vegetables

Essas regras apresentaram maior Lift e alta confiança, indicando forte relação entre os produtos.

💡 Como aplicar para aumentar as vendas:
Promoções combinadas (descontos em produtos comprados juntos).

Recomendação de produtos relacionados no caixa ou e-commerce.

Organização de prateleiras para estimular compras complementares.

🧾 Conclusão
O projeto demonstra como técnicas de aprendizado não supervisionado podem gerar insights de negócio em contextos reais de varejo.
A partir da análise de regras de associação, o supermercado pode aumentar o ticket médio, melhorar a experiência do cliente e otimizar o layout das lojas.

📁 Arquivo Gerado:
regras_associacao.pkl — contém o DataFrame com as principais regras de associação para futuras análises e recomendações.
