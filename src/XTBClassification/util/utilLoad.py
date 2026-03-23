from XTBClassification.util.utilJson import validate_files_exist, validate_json_structure, SCHEMA_FIT
import json

def load_json_and_validate(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    validate_json_structure(data, SCHEMA_FIT)
    validate_files_exist(data)
    return data
