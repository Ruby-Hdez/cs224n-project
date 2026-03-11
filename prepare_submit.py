# Creates a zip file for submission on Gradescope.

import os
import zipfile
import re

def _sentiment_prediction_files():
    """
    For the base autograder, include only the 8 sentiment prediction CSVs.
    Including other CSVs (e.g., paraphrase outputs) can crash naive parsers that expect comma CSVs.
    """
    if not os.path.isdir("predictions"):
        return []
    pat = re.compile(r"^(last-linear-layer|full-model)-(sst|cfimdb)-(dev|test)-out\.csv$")
    return [f"predictions/{p}" for p in os.listdir("predictions") if pat.match(p)]

required_files = [p for p in os.listdir('.') if p.endswith('.py')] + \
                 _sentiment_prediction_files() + \
                 [f'models/{p}' for p in os.listdir('models')] + \
                 [f'modules/{p}' for p in os.listdir('modules')]

def main():
    aid = 'cs224n_default_final_project_submission'

    with zipfile.ZipFile(f"{aid}.zip", 'w') as zz:
        for file in required_files:
            zz.write(file, os.path.join(".", file))
    print(f"Submission zip file created: {aid}.zip")

if __name__ == '__main__':
    main()
