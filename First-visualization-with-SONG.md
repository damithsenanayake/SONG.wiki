SONG like any other dimensionality reduction algorithm can be used to visualize high-dimensional data on a low-dimensional visualization space. The implementation is based on the ```scikit-learn``` Base Estimators API. Running the SONG algorithm to obtain visualizations is fairly simple. 

```python
from song import SONG # import the SONG library
import matplotlib.pyplot as plt # as usual, let's use matplotlib for plotting
from sklearn.datasets import load_digits # Let's use some sample data courtesy of scikit-learn

data , l= load_digits(10, return_X_y=True) # Load your data 

Y = SONG().fit_transform(data).T # run the SONG algorithm on the loaded data

plt.scatter(Y[0], Y[1], c = l)

plt.show()
```

Now, we have our first visualization using the SONG algorithm.

 ![UCI Digits visualised using SONG](https://i.ibb.co/jvNdK2H/song-sample.png)

However, as we will see later, the strength of SONG is not in how it is capable of providing visualizations of clusters, which can also be done using UMAP or t-SNE for many practical purposes, but in its ability to provide incremental visualizations. 

