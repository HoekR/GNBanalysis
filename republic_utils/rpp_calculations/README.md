# RPP Calculations Project

This project implements calculations for the RPP (Relative Presence Probability) metric, which is used to analyze the presence of individuals (e.g., politicians) in relation to mentions over time.

## Project Structure

```
rpp_calculations
├── src
│   ├── __init__.py
│   ├── rpp_calculations.py  # Contains functions for RPP calculations
│   └── rpp_plotting.py      # Contains functions for visualizing RPP data
├── tests
│   └── test_rpp_calculations.py  # Unit tests for RPP calculations
├── pyproject.toml             # Project metadata and dependencies
├── requirements.txt            # Required Python packages
├── .gitignore                  # Files and directories to ignore in Git
└── README.md                   # Project documentation
```

## Installation

To install the required packages, run:

```
pip install -r requirements.txt
```

## Usage

1. **Calculating RPP**: Use the functions in `src/rpp_calculations.py` to compute RPP values based on presence data and mention dates.
2. **Visualizing RPP**: Use the functions in `src/rpp_plotting.py` to create visualizations of the calculated RPP data.

## Running Tests

To ensure the calculations are correct, run the tests located in the `tests` directory:

```
pytest tests/test_rpp_calculations.py
```

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.