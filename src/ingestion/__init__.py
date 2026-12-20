"""Pipeline ETL offline de ingesta y validación de convenios PDF a Markdown Silver.

Este paquete NO se importa en tiempo de ejecución desde `src.app`, `src.graph` ni `src.retrieval`;
se ejecuta únicamente bajo demanda para incorporar o auditar documentos en `data/processed/`.
"""
