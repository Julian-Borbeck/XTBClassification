from XTBClassification.util.utilJson import validate_files_exist, validate_files_exist_gaussian, validate_json_structure, SCHEMA_FIT, SCHEMA_FIT_GAUSSIAN
import json

def load_json_and_validate(json_path, isMlSchema = True):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if(isMlSchema):
        validate_json_structure(data, SCHEMA_FIT)
        validate_files_exist(data)
    else:
        validate_json_structure(data, SCHEMA_FIT_GAUSSIAN)
        validate_files_exist_gaussian(data)
        
    return data
