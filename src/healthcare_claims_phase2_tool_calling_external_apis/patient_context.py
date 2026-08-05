def get_patient_context() -> dict:
    return {
        "patient_id": "P-0001",
        "name": "Jane Doe",
        "age": 47,
        "conditions": ["hypertension", "type 2 diabetes"],
        "recent_claims": [
            {"date": "2026-06-01", "service": "office visit", "amount": "$120"},
            {"date": "2026-06-15", "service": "lab test", "amount": "$85"},
        ],
    }