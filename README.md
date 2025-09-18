# Breast Cancer Classification Analysis

A comprehensive machine learning analysis of the Wisconsin Diagnostic Breast Cancer dataset, comparing multiple classification algorithms for medical diagnosis.

## Project Overview

This project demonstrates advanced machine learning techniques applied to medical diagnosis, specifically breast cancer classification using features extracted from digitized images of cell nuclei. The analysis includes exploratory data analysis, model comparison, and performance evaluation using industry-standard metrics.

## Features

- **Comprehensive EDA**: Statistical analysis and visualization of feature distributions
- **Multiple Algorithms**: Comparison of KNN, SVM, and Logistic Regression models
- **Rigorous Evaluation**: Cross-validation, confusion matrices, and ROC analysis
- **Professional Visualization**: Dark-themed charts and performance comparisons
- **Clinical Focus**: Emphasis on metrics relevant to medical diagnosis

## Dataset

The Wisconsin Diagnostic Breast Cancer dataset contains:
- **569 samples** (357 benign, 212 malignant)
- **30 features** computed from cell nuclei characteristics
- Features include radius, texture, perimeter, area, smoothness, compactness, concavity, symmetry, and fractal dimension

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/breast-cancer-ml-analysis.git
cd breast-cancer-ml-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run the Complete Analysis

Execute the main analysis script:
```bash
python analysis.py
```

This will:
- Load and analyze the dataset
- Generate exploratory data visualizations
- Train and evaluate three classification models
- Create performance comparison charts
- Output detailed performance metrics

### View Results

Open `index.html` in your web browser to view the complete analysis with:
- Interactive visualizations
- Model performance comparisons
- Detailed methodology
- Key findings and insights

## Project Structure

```
breast-cancer-ml-analysis/
├── analysis.py              # Main analysis script
├── index.html              # Results webpage
├── style.css               # Dark theme styling
├── requirements.txt        # Python dependencies
├── assets/                 # Generated visualizations
│   ├── all_data_distribution.png
│   ├── malignant_distribution.png
│   ├── benign_distribution.png
│   ├── model_comparison.png
│   └── confusion_matrices.png
└── README.md              # This file
```

## Methodology

### Data Preprocessing
- Standardization using StandardScaler
- Stratified train-test split (80/20)
- Feature scaling for optimal model performance

### Models Evaluated
1. **K-Nearest Neighbors** (k=5)
2. **Support Vector Machine** (RBF kernel)
3. **Logistic Regression** (L2 regularization)

### Validation Strategy
- 5-fold stratified cross-validation
- Multiple performance metrics (accuracy, ROC-AUC, precision, recall)
- Independent test set evaluation

## Key Results

| Model | CV Accuracy | Test Accuracy | Test ROC-AUC |
|-------|-------------|---------------|---------------|
| KNN | 0.925 ± 0.031 | 0.930 | 0.969 |
| SVM | 0.956 ± 0.025 | 0.965 | 0.995 |
| **Logistic Regression** | **0.951 ± 0.025** | **0.965** | **0.996** |

All models demonstrated excellent performance with test accuracies exceeding 93% and ROC-AUC scores above 0.96, indicating strong diagnostic potential.

## Technical Skills Demonstrated

- **Data Analysis**: Pandas, NumPy for data manipulation and analysis
- **Visualization**: Matplotlib, Seaborn for statistical graphics
- **Machine Learning**: Scikit-learn for model training and evaluation
- **Model Validation**: Cross-validation, performance metrics, ROC analysis
- **Statistical Analysis**: Distribution analysis, comparative statistics
- **Web Development**: HTML/CSS for professional result presentation

## Dependencies

- Python 3.7+
- NumPy: Numerical computing
- Pandas: Data manipulation and analysis
- Matplotlib: Static plotting and visualization
- Seaborn: Statistical data visualization
- Scikit-learn: Machine learning algorithms and tools
- Jupyter: Interactive development environment (optional)

## Contributing

This project is designed as a portfolio demonstration. For suggestions or improvements:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is open source and available under the MIT License.

## Contact

**Jake Medeiros**
- LinkedIn: [linkedin.com/in/jakemedeiros](https://linkedin.com/in/jakemedeiros)
- GitHub: [github.com/jakemedeiros7](https://github.com/jakemedeiros7)
- Email: jakemedeiros7@gmail.com

---

*This analysis demonstrates machine learning techniques for medical diagnosis applications, showcasing data science skills relevant to healthcare technology and biomedical informatics.*