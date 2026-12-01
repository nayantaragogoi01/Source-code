# Source-code
This repository contains MATLAB and Python code developed for the study titled: An inventory model for multi-component products in a closed-loop supply chain

# Readme.txt
Description of the files and how to use the code


## Contents


# MATLAB
- ga_clsc_j6_new.m (GA algorithm for component-level management i.e., number of components=6)
- ga_clsc_j1_new.m (GA algorithm for product-level management i.e., number of components=1)
- ga_clsc_j9.m (GA algorithm under finer disassembly scenario i.e., number of components=9)

# Python
- DE_clsc_j6_pymoo.py (DE algorithm for component-level management i.e., number of components=6 using Pymoo package)

## Requirements
- MATLAB R2022b or later  
- Optimization Toolbox  
- Python 3.12 or later  
- Pymoo package (install using `pip install pymoo`)


## How to Run
1. Open the MATLAB script corresponding to selected management scenario (component-level/ product-level/finer disassembly).
2. Run the script to load the parameters and execute the optimization problem.
3. The output under all management scenarios will be stored in fp (objective function value).
4. The value of all decision variables and dependent variables will be displayed in the command window along with the plot for convergence of the algorithm.
5. Run the python script `DE_clsc_j6_pymoo.py’ to compute the result under component-level management using DE algorithm. 


### Optional:
You may modify algorithm parameters such as population size, generations, crossover probability or mutation probability within the MATLAB scripts to analyze different experimental scenarios.
