import pandas as pd
from datetime import datetime
import os

def log_data(EAR, yawn, score):
    """
    Phase 9: Logging System.
    Appends execution metrics to CSV.
    """
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "results.csv")
    
    data = {
        "time": datetime.now(),
        "EAR": EAR,
        "yawn": yawn,
        "score": score
    }

    df = pd.DataFrame([data])
    
    # Avoid writing header if file already exists
    write_header = not os.path.exists(log_file)
    df.to_csv(log_file, mode='a', header=write_header, index=False)
