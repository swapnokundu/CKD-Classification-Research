"""Canonical feature contract copied from the audited Stage 6 notebook."""
CATEGORICAL_COLS = [
    "Gender", "Ethnicity", "SocioeconomicStatus", "EducationLevel", "Smoking",
    "FamilyHistoryKidneyDisease", "FamilyHistoryHypertension",
    "FamilyHistoryDiabetes", "PreviousAcuteKidneyInjury",
    "UrinaryTractInfections", "ACEInhibitors", "Diuretics", "Statins",
    "AntidiabeticMedications", "Edema", "HeavyMetalsExposure",
    "OccupationalExposureChemicals", "WaterQuality",
]
NUMERIC_COLS = [
    "Age", "BMI", "AlcoholConsumption", "PhysicalActivity", "DietQuality",
    "SleepQuality", "SystolicBP", "DiastolicBP", "FastingBloodSugar", "HbA1c",
    "SerumCreatinine", "BUNLevels", "GFR", "ProteinInUrine", "ACR",
    "SerumElectrolytesSodium", "SerumElectrolytesPotassium",
    "SerumElectrolytesCalcium", "SerumElectrolytesPhosphorus", "HemoglobinLevels",
    "CholesterolTotal", "CholesterolLDL", "CholesterolHDL",
    "CholesterolTriglycerides", "NSAIDsUse", "FatigueLevels", "NauseaVomiting",
    "MuscleCramps", "Itching", "QualityOfLifeScore", "MedicalCheckupsFrequency",
    "MedicationAdherence", "HealthLiteracy",
]
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS
EXCLUDED_COLUMNS = ["PatientID", "DoctorInCharge"]
TARGET_COLUMN = "Diagnosis"
EXPECTED_ROWS = 1659
EXPECTED_COLUMNS = 54
EXPECTED_SHA256 = "e36788fb35b09823cdacf6303df2d37be8e4e8c7d871cdfc3736b72fec6b4746"
