# PRODTI

## Dependencies

Quick install: `pip install -r requirements.txt`

Dependencies:

- python 3.8+
- pytorch >=1.2
- numpy
- sklearn
- tqdm
- prefetch_generator

## Usage

`python main.py <dataset> `

- `dataset` : `DrugBank` , `BioSNAP` ,  `GPCRs` ,  `ion_channel` or davis
  
  ## Repository Structure

- Data: the dataset used in the paper.

- utils: A collection of utility functions and helper tools.

- config.py: Configuration file for model and experiment settings.

- LossFunction.py: Implementation of the loss functions used in the paper.

- main.py: The main entry point of the project.

- model.py: Implementation of the proposed model in the paper.

- README.md: Project description and usage instructions.

- requirements.txt: List of required dependencies and libraries.

- RunModel.py: Scripts for training, validation, and testing.
