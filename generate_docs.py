import os
import json
import glob

def get_notebook_description(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
            # Look for the first markdown cell
            for cell in data['cells']:
                if cell['cell_type'] == 'markdown':
                    # Return the first line or a short summary
                    return "".join(cell['source']).split('\n')[0].strip('# ')
            return "No description found."
        except Exception as e:
            return f"Error reading file: {e}"

def main():
    notebooks = sorted(glob.glob("[0-9][0-9]_*.ipynb"))
    
    print("# Notebook Documentation\n")
    print("| Notebook | Description |")
    print("| :--- | :--- |")
    
    for nb in notebooks:
        desc = get_notebook_description(nb)
        print(f"| [{nb}]({nb}) | {desc} |")

if __name__ == "__main__":
    main()