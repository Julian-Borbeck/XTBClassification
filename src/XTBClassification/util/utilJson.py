import json
from pathlib import Path
from jsonschema import Draft202012Validator

SCHEMA_FIT = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ReceptorLigandInput",
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "receptor_xyz",
            "receptor_esp",
            "receptor_eldens",
            "ligands"
        ],
        "properties": {
            "receptor_xyz": {"type": "string", "minLength": 1, "pattern": r"\.xyz$"},
            "receptor_esp": {"type": "string", "minLength": 1, "pattern": r"\.cube$"},
            "receptor_eldens": {"type": "string", "minLength": 1, "pattern": r"\.cube$"},
            "ligands": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "ligand_xyz",
                        "ligand_esp",
                        "ligand_eldens",
                        "sdf_files"
                    ],
                    "properties": {
                        "ligand_xyz": {"type": "string", "minLength": 1, "pattern": r"\.xyz$"},
                        "ligand_esp": {"type": "string", "minLength": 1, "pattern": r"\.cube$"},
                        "ligand_eldens": {"type": "string", "minLength": 1, "pattern": r"\.cube$"},
                        "sdf_files": {
                            "type": "array",
                            "minItems": 1,
                            "items": {"type": "string", "minLength": 1, "pattern": r"\.sdf$"}
                        }
                    }
                }
            }
        }
    }
}

SCHEMA_FIT_GAUSSIAN = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ReceptorLigandSDFInput",
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "receptor_xyz",
            "ligands"
        ],
        "properties": {
            "receptor_xyz": {
                "type": "string",
                "minLength": 1,
                "pattern": r"\.xyz$"
            },
            "ligands": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "sdf_files"
                    ],
                    "properties": {
                        "sdf_files": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "string",
                                "minLength": 1,
                                "pattern": r"\.sdf$"
                            }
                        }
                    }
                }
            }
        }
    }
}

def validate_json_structure(data, SCHEMA):
    validator = Draft202012Validator(SCHEMA)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        messages = []
        for err in errors:
            path = " -> ".join(str(x) for x in err.path)
            messages.append(f"{path or '<root>'}: {err.message}")
        raise ValueError("Schema validation failed:\n" + "\n".join(messages))

def validate_files_exist(data):
    errors = []

    for i, receptor_entry in enumerate(data):
        receptor_files = [
            ("receptor_xyz", receptor_entry["receptor_xyz"]),
            ("receptor_esp", receptor_entry["receptor_esp"]),
            ("receptor_eldens", receptor_entry["receptor_eldens"]),
        ]

        for field, filepath in receptor_files:
            if not Path(filepath).is_file():
                errors.append(f"[{i}].{field}: file does not exist: {filepath}")

        for j, ligand in enumerate(receptor_entry["ligands"]):
            ligand_files = [
                ("ligand_xyz", ligand["ligand_xyz"]),
                ("ligand_esp", ligand["ligand_esp"]),
                ("ligand_eldens", ligand["ligand_eldens"]),
            ]

            for field, filepath in ligand_files:
                if not Path(filepath).is_file():
                    errors.append(f"[{i}].ligands[{j}].{field}: file does not exist: {filepath}")

            for k, sdf_path in enumerate(ligand["sdf_files"]):
                if not Path(sdf_path).is_file():
                    errors.append(f"[{i}].ligands[{j}].sdf_files[{k}]: file does not exist: {sdf_path}")

    if errors:
        raise ValueError("File validation failed:\n" + "\n".join(errors))


def validate_files_exist_gaussian(data):
    errors = []

    for i, receptor_entry in enumerate(data):
        receptor_files = [
            ("receptor_xyz", receptor_entry["receptor_xyz"]),
        ]

        for field, filepath in receptor_files:
            if not Path(filepath).is_file():
                errors.append(f"[{i}].{field}: file does not exist: {filepath}")

        for j, ligand in enumerate(receptor_entry["ligands"]):
            for k, sdf_path in enumerate(ligand["sdf_files"]):
                if not Path(sdf_path).is_file():
                    errors.append(f"[{i}].ligands[{j}].sdf_files[{k}]: file does not exist: {sdf_path}")

    if errors:
        raise ValueError("File validation failed:\n" + "\n".join(errors))