import pandas as pd
from pathlib import Path

#потом можно вынести в файл конфигурации
OUTPUT_DIR_JSON = Path('../data/json_from_llm')
REQUIRED_COLUMNS = ['V', 'W', 'Y', 'Z', 'AK']

def load_data(file_source):
    df = pd.read_excel(file_source, dtype=str)

    loss = set(REQUIRED_COLUMNS) - set(df.columns)
    if loss:
        raise KeyError(f"В файле отсутствуют обязательные столбцы: {loss}")

    df = df[REQUIRED_COLUMNS].copy()

    df = df.fillna('')
    df['Y'] = df['Y'].str.strip()
    df['Z'] = df['Z'].str.strip()

    output_file = Path(OUTPUT_DIR_JSON, 'incidents.json')

    df.to_json(output_file, orient='records', ensure_ascii=False, indent=2)
