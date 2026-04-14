## Interpretaion (what happen when I run a py file )


The regularization path shows that as C increases model constrains decrease and cofficients grow in magnitude.

Under L1 regularization several features shrink exactly to zero indicating automatic feature selection and sparsity .

In contrast L2 regularization reduces coefficient values smoothy but retains all feature without eliminating any .

Based on the result L1 provides a more interpretable model by removing less important feature while L2 maintains all predictors but controls overfitting through shrinkage .

For this dataset L1 is preferable if model simplicity and feature selection are the priority where L2 is more suitable if all feature are assumed to contribute to prediction.