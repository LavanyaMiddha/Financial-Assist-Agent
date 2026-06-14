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


class DatasetSchema(BaseModel):
    columns: list[ColumnTypeInference]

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
            column.column_name: {
                "datatype": column.datatype.value,
                "datetime_format": column.datetime_format,
                "definition": column.definition,
            }
            for column in schema.columns
        }
    
if __name__ == "__main__":
    parser = CSVParser(Path("C:/Financial-Assist-Agent/data/financial_100_rows.csv"))   

    schema = parser.infer_schema()

    print(schema.model_dump_json(indent=2))