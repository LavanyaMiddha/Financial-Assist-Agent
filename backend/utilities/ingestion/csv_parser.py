from enum import Enum
from pathlib import Path
from typing import Optional
import random
import os
from dotenv import load_dotenv

import pandas as pd
from pydantic import BaseModel, Field

from google import genai
from google.genai import types

class ColumnDataType(str, Enum):
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    DATETIME = "datetime"


class ColumnTypeInference(BaseModel):
    column_name: str

    datatype: ColumnDataType = Field(
        description="Inferred datatype of the column"
    )

    datetime_format: Optional[str] = Field(
        default=None,
        description=(
            "Python strptime format. "
            "Only populated when datatype=datetime."
        ),
    )

    definition: str = Field(
        description=(
            "Short semantic definition of the column suitable "
            "for vector embeddings and schema understanding."
        )
    )

    nullable: bool = True
    is_unique: bool = False

class DatasetSchema(BaseModel):
    columns: list[ColumnTypeInference]
    primary_key: list[str] = Field(
        default_factory=list,
        description="List of columns forming the primary key (supports composite keys)"
    )

class CSVParser:

    load_dotenv()

    SYSTEM_PROMPT = """
        You are an expert data engineer and schema inference engine.

        Infer:

        1. datatype
        2. datetime_format (if datetime)
        3. semantic definition

        Allowed datatypes:

        - string
        - integer
        - float
        - datetime
        
        Also infer
        - nullable: whether column can contain missing values
        - is_unique: whether values appear unique across rows
        - is_primary_key: true only if it uniquely identifies rows

        Rules:

        INTEGER
        Whole numbers only.

        FLOAT
        Decimal values.

        DATETIME
        Date/time values. Return Python strptime format.

        STRING
        Everything else.

        Definitions should be concise and useful for:
        - vector embeddings
        - metadata catalogs
        - semantic search

        PRIMARY KEY RULES:

            - Primary key is a LIST of columns
            - It may contain 1 or more columns (composite key allowed)
            - If multiple columns together uniquely identify rows, include ALL of them
            - If no valid key exists, return empty list []

            Examples:

            Single column PK:
            ["customer_id"]

            Composite PK:
            ["order_id", "product_id"]

            No PK:
            []
        Return only valid structured output.
        """

    def __init__(
        self,
        file_path: Path
    ):
        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"File does not exist: {self.file_path}"
            )

        self.df = pd.read_csv(
            self.file_path,
            low_memory=False,
        )

        self.client = genai.Client(
            api_key=os.getenv('GEMINI_API_KEY')
        )

        self.model = "gemini-3.1-flash-lite"

    def extract_columns(self) -> list[str]:
        return self.df.columns.tolist()

    def _sample_unique_values(
        self,
        series: pd.Series,
        max_samples: int = 25,
    ) -> list[str]:

        unique_values = (
            series.dropna()
            .astype(str)
            .drop_duplicates()
            .tolist()
        )

        if len(unique_values) <= max_samples:
            return unique_values

        return random.sample(
            unique_values,
            max_samples,
        )

    def _build_column_profile(
        self,
        series: pd.Series,
    ) -> dict:

        return {
            "column_name": series.name,
            "sample_values": self._sample_unique_values(series),
            "row_count": int(len(series)),
            "null_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
            "null_percentage": float(series.isna().mean()),
            "unique_percentage": float(series.nunique(dropna=True) / len(series)),
            "is_high_cardinality": series.nunique(dropna=True) / len(series) > 0.9,
        }

    def infer_schema(self) -> DatasetSchema:

        profiles = [
            self._build_column_profile(
                self.df[column]
            )
            for column in self.extract_columns()
        ]

        prompt = f"""
                {self.SYSTEM_PROMPT}

                Dataset column profiles:

                {profiles}
        """

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DatasetSchema,
                temperature=0,
            ),
        )

        return response.parsed

    def column_definitions(self) -> dict:

        schema = self.infer_schema()

        return {
            col.column_name: {
                "datatype": col.datatype.value,
                "datetime_format": col.datetime_format,
                "definition": col.definition,
                "nullable": col.nullable,
                "unique": col.is_unique,
            } for col in schema.columns
        }, schema.primary_key
    
if __name__ == "__main__":
    parser = CSVParser(Path("C:/Financial-Assist-Agent/data/financial_100_rows.csv"))   

    schema = parser.infer_schema()

    print(schema.model_dump_json(indent=2))