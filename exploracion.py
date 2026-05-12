import pandas as pd

# Cargar datos
df = pd.read_csv('data/results.csv')

# Primeras filas
print(df.head())

# Info general
print(df.info())

# Cuántos partidos hay
print(f"\nTotal de partidos: {len(df)}")

# Columnas disponibles
print(f"\nColumnas: {df.columns.tolist()}")

# Valores nulos
print(f"\nNulos por columna:\n{df.isnull().sum()}")

# Torneos disponibles
print(f"\nTorneos únicos: {df['tournament'].nunique()}")
print(df['tournament'].value_counts().head(10))