"""Use the first non-empty key from the environment, root file or backend file."""
import os
from pathlib import Path
from dotenv import dotenv_values,load_dotenv
KEYS=("GOOGLE_API_KEY","OPENAI_API_KEY","GLM_API_KEY")
def configure():
    here=Path(__file__).resolve().parent
    for path in (here.parent/'.env',here/'.env'):
        if not path.is_file():
            continue
        values=dotenv_values(path,encoding='utf-8-sig')
        load_dotenv(path,encoding='utf-8-sig')
        for key in KEYS:
            if not os.getenv(key,'').strip() and (values.get(key) or '').strip():
                os.environ[key]=values[key].strip()
