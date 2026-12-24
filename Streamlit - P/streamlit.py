import streamlit as sp
import pandas as pd
import numpy as np


## App Title
sp.title("Streamlit App")

##simple text display
sp.write("This is a simple text  for the app")

# Create a sample dataframe
df = pd.DataFrame({
    "first column": [1, 2, 3, 4],
    "second column": [5, 6, 7, 8],
})

# Display the dataframe in the app
sp.write("Here's a sample dataframe:")
sp.dataframe(df)

# create a simple line chart 
chart_data = pd.DataFrame(
    np.random.randn(20, 3),
    columns=['a', 'b', 'c'])    
sp.line_chart(chart_data)