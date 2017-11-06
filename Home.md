### Contents
- [Data](#data)
  - [Raw Dataset](#raw-dataset)
  - [Pre-Processing](#pre-processing)
    - [Dealing With Nulls](#dealing-with-nulls)
    - [Sorting](#sorting)
    - [Normalisation](#normalisation)
    - [Discretisation](#discretisation)
- [Batching](#batching)
    - [Raw 3-Dimensional Data Arrays](#raw-3-dimensional-data-arrays)
    - [Sorting Prior to Batching](#sorting-prior-to-batching)
    - [Results of Sorting Algorithms](#results-of-sorting-algorithms)
    - [Batching Algorithm](#batching-algorithm)
    - [Padding](#padding)
    - [Masking](#masking)

# Data

## Raw Dataset

* 1,710,756 rows x 111 columns
* Financial portfolio of 1424 financial instrument IDs and 1813 timestamps
* IDs: [0, 6, 7, ..., 2156, 2158]
* Timestamps: [0, ..., 1812]
* ID Lifespan: Each ID exists in the portfolio across a single continuous subset of the 1813 timestamps
* 108 features and 1 label per ID for each timestamp that the ID exists in the portfolio
* Each row corresponds to the 108 features and single label for an ID at a single timestamp
* Rows are sorted by ascending timestamp and then by ascending ID
* There are plenty of null values in the 108 features of the dataset

| id | timestamp | derived_0 | ... | derived_4 | fundamental_0 | ... | fundamental_63 | technical_0 | ... | technical_3 | technical_5 | ... | technical_44 | y |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0 |...|...|...|...|...|...|...|...|...|...|...|...|...|
| 11 | 0 |...|...|...|...|...|...|...|...|...|...|...|...|...|
| 12 | 0 |...|...|...|...|...|...|...|...|...|...|...|...|...|
| 25 | 0 |...|...|...|...|...|...|...|...|...|...|...|...|...|
| ... | ... |...|...|...|...|...|...|...|...|...|...|...|...|...|
| 10 | 1 |...|...|...|...|...|...|...|...|...|...|...|...|...|
| 11 | 1 |...|...|...|...|...|...|...|...|...|...|...|...|...|
| 12 | 1 |...|...|...|...|...|...|...|...|...|...|...|...|...|
| 25 | 1 |...|...|...|...|...|...|...|...|...|...|...|...|...|
| ... | ... |...|...|...|...|...|...|...|...|...|...|...|...|...|


## Pre-Processing

### Dealing With Nulls

Initially, in order to create the most simple Neural Network possible, I decided to simply fill in all null values with the mean value of its column, thus preventing the network from attempting to make calculations with nulls and crashing execution.

This filling of nulls with the mean soon changed to filling them with the value of 0 for reasons outlined when it came to [normalising the data](#normalisation).

### Sorting

To facilitate my [batching algorithm](#batching), I had to re-order the dataset by grouping by ID and then sorting them by ID exit, ID entry, timestamp giving the following structure:

| id | timestamp | ... |
|----|-----------|-----|
| 1314 | 0 | ... |
| 1314 | 1 | ... |
| 1314 | 2 | ... |
| 899 | 0 | ... |
| 899 | 1 | ... |
| 899 | 2 | ... |
| 899 | 3 | ... |
| 899 | 4 | ... |
| 1063 | 1 | ... |
| 1063 | 2 | ... |
| 1063 | 3 | ... |
| 1063 | 4 | ... |
| 430 | 0 | ... |
| 430 | 1 | ... |
| 430 | 2 | ... |
| 430 | 3 | ... |
| 430 | 4 | ... |
| 430 | 5 | ... |
| ... | ... | ... |

### Normalisation

**Feature Normalisation**

Due to the large amount of null values in the dataset, I came to the conclusion that normalising all features to 0 mean would then allow me to fill in all null values with 0. My reasoning behind this was that, firstly the mean, variance, etc. of the data would remain unaffected, and secondly, when feeding the data through the network, all null values now set to 0 would force the internal matrix multiplications of these values also to equate to 0, thus not effecting the output. However, when the bias is added at the output of a layer in the network, these values filled with 0 would now no longer be 0 and thus would produce an prediction different to the corresponding label of 0, thus providing an undesired error which would then be accounted for in the backpropagation and hence these errors would influence the backpropagation. To overcome this problem, I employed a technique known as [masking](#masking).

In order to achieve this described normalisation to 0 mean, my first choice was to use a Z-Score normalisation:

<p align="center">
<img src="http://mathurl.com/y9pw597o.png" alt="Z-Score Formula">
</p>

Z-Score Normalisation produces the 0 mean I desired, while also aligning the 1st standard deviation to the range [-1, +1]. However, I quickly realised that, due to some values in the dataset being so large (max value is 1.0e+18) and hence a great distance away from the 1st standard deviation, these values would then still take a substantial value when normalised with Z-Score (this value of 1.0e+18 gets normalised to 132). I decided to keep the entire dataset within the range [-1, +1]

To combat these still very large values after Z-Score normalisation, I kept the 0 mean normalisation due to its benefits when dealing with the nulls, but not continue to divide each value by the feature's standard deviation, and instead devised the following replacement:

* If the absolute value of the feature's maximum value is greater than that of the feature's minimum value, divide each value by the absolute value of feature's max
* Otherwise, if the opposite is true, I divide it by the absolute value of the feature's min

<p align="center">
<img src="http://mathurl.com/yd649zrq.png" alt="Normalise to [-1,1]">
</p>

This gives a normalisation where the value of the feature at the greatest distance away from the mean takes the value of 1 if it is positive and -1 if negative. All other values in the feature are then squashed proportionally.

The overall result of this normalisation is a 0 mean and all values within a distance of 1 from this mean.

<p align="center">
<img src="https://i.imgur.com/DvsaNU4.png" alt="derived_0 normalised">
</p>

<p align="center">
<img src="https://imgur.com/ZFZKAR7.png" alt="fundamental_3 normalised">
</p>

**Label Normalisation**

All label values in the 'y' column of the dataset are originally within the range [-0.01, +0.01]. These will always need to be normalised to the output range of whatever [activation function](#) is being used within the network.

I originally chose to use the [ReLU activation function](#) which produces output in the range [0, inf], and so I normalised the labels to the range [0, 1] so that my network would learn to improve its predictions output from the ReLU activations of range [0, inf] to valid predictions in the range [0, 1]. I later instead created my own [variant of the ReLU activiation](#) function which limits the predictions to the range [0, 1].

### Discretisation

*TO DO*

# Batching

Batching is a method of executing several forward passes of data in the network, calculating the error in predictions made for each, and hence the mean error across the batch of forward passes. Once the entire batch has been processed through the network, the mean error is then used in the [backpropagation](#backpropagation) where gradient descent is used to tune the parameters within the network such that this loss is minimised, and the predictions converge in terms of accuracy. Each batch of my network will be across multiple IDs, with each of these spanning over the same sequence of timestamps.

As a Recurrent Neural Network is [unrolled](#unrolling-a-recurrent-neural-network) into individual feed-forward networks, each sequence passed as input into my network must be of length equal to the number of time steps that my LSTM is unrolled into. In order to achieve this, the data must be batched into `batchSize` number of IDs spanning over `sequenceLength` number of continuous timestamps. This is implemented by [padding](#padding) my inputs and labels before they are fed into the network.

## Raw 3-Dimensional Data Arrays

Since I imported the data into a Pandas DataFrame, it is in the form of a 2-dimensional table. This 2-D format is very impractical when it comes to attempting to segregate and batch the data, and pass it into a Neural Network. To better structure my data, I created two 3-Dimensional arrays, one for input and one for labels, which are simply a refactoring and reshaping of the original DataFrame. The input array, `inputMatrix` has the shape (1424, ?, 108) with the 1st dimension corresponding to each of the 1424 IDs (in order), the second dimension having varying lengths per ID as it correspdonds to (in order) the timestamps that this ID exists for, and the 3rd dimension corresponds to the 108 features. Thus, each element of the 3-D array corresponds to the value of a given feature, at a given timestamp for a given ID. The label 3-Dimensional array, `labelMatrix`, holds an equivalent format but with the 3rd dimension having length 1, corresponding to the label, or y-value, for that ID at that timestamp.

I also created a dictionary to assist with the indexing of these 3-D arrays. This dictionary `ID_TS_dict` has as its keys the 1424 IDs, and each corresponding value is an ordered list of the timestamps that the ID exists for. I also created `IDs` which is an ordered list of all the IDs in the dataset.

To give an example:

If `IDs = [0, 1, 4, 5, 6, 7, ...]`, then ID 6 has index 4 and if `ID_TS_dict[IDs[4]]` returned the list `[0, 1, 2, 3, 4, 5, 56, 57, 58, ...]` then this list is all the timestamps for which ID 6 has features for - timestamp 57 is the 8th timestamp (index 7) that ID 6 exists for. Thus, I know that `inputMatrix[4][7]' would return the 108 features that belong to ID 6 at timestamp 57.

## Sorting Prior to Batching

Due to the initial ordering of the dataset, there is somewhat randomness and no sorted structure in terms of IDs spanning over similar ranges of timestamps  lying adjacent to each other in the data. In order for me to create the most efficient and useful batches to pass into the network, I would need to reorder the data to maximise the number of IDs that exists per timestamp in the batches. In other words, I need to structure the dataset so that there is maximum overlaps in timestamps across adjacent IDs.

My first thought on how to achieve this was to simply reorder the IDs in concordance to the length of their lifespan. Here is a visualisation of this sorting and batching technique:

<p align="center">
<img src="https://i.imgur.com/gEyaKpV.jpg" alt="BatchingSortedByLifespan">
</p>

In terms of adjacent IDs overlapping each other on the timestamps they exist for, this method of sorting works well for the IDs that span the entire, or most, of the total number of timestamps. Unfortunately, for the IDs of shorter lifespans, this likelihood is far more sporadic, and in terms of the actual dataset being used, it is very likely that adjacent timestamps will not overlap at all given that there are 1813 timestamps in the portfolio, yet some IDs only exists for less than 20 of these. In addition to this, the same issue means that far more padding is needed than could be necessary. The idea in terms of the diagram is to maximise the ratio of green squares to grey ones when creating batches.

My next solution was to either sort the dataset in order of the timestamps that the ID enters the portfolio followed by the timestamp that it leaves the portfolio (IDstart, IDend), or else the opposite of (IDend, IDstart). I do not think that there is any way in which one of these sorting methods would benefit over the other Both of these methods are visualised below, and both in terms of the sample data in these images, as well as - more importantly - the actual data being used, there appears to be far less padding needed when sorting by ascending IDend and then by ascending IDstart.

**Sorting by IDstart, IDend:**

<p align="center">
<img src="https://i.imgur.com/PMH57LS.jpg" alt="BatchingSortedByStart">
</p>


**Sorting by IDend, IDstart:**

<p align="center">
<img src="https://i.imgur.com/BXGe76k.jpg" alt="BatchingSortedByEnd">
</p>

### Results of Sorting Algorithms

The visualisations below show the timespsans that each ID exists over. The x-axis contains the 1813 timestamps and the y-axis contains the 1424 IDs. A light blue plot at point (i, j) means that ID j has features at timestamp i. Therfore, each horizontal strip of light blue plots corresponds the lifespan of a given ID within the total range of timestamps in the dataset. In terms of finding an optimal sorting approach in terms of efficient batching, a simple way to think of the objective here would be to maximise the overlap of light blue strips between adjacent IDsm or to collect the light blue areas into the largest clusters as possible.

**Original Data:**

Below is the spread of the IDs lifespans in the original ordering of the data, with the IDs being sorted ascendingly. At the time of first implementing these algorithms, I was unaware that IDs in the dataset may enter and exit the portfolio more than once. This means that some IDs may have "broken lifepsans" - i.e. they don't span a single, continuous range of timestamps.

<p align="center">
<img src="https://i.imgur.com/m3hoR6E.png" alt="OriginalData">
</p>

**Sorting By Lifespan:**

Next was my initial basic solution to simply reorder the IDs in ascending order of their total lifespan, as shown here. Evidently, this worked well for the IDs spanning all or the majority of the timespans, but for IDs of shorter timespans, this method is very poor as it does not take into account the period within the time series that each ID exists for. An ID could exist for the first 10 timestamps in the portfolio, and another could exists just for the last 10 and these two IDs would be grouped together, despite the fact that they are as far away as possible from each other when considering overlaps. As I had also not yet realised that IDs could have broken lifepsans when using this algorithm, the fact that this turned out to be true further reduces its efficiency.

<p align="center">
<img src="https://i.imgur.com/MBp7whn.png" alt="SortedByLifespan">
</p>

**Sorting By IDstart, IDend:**

I shortly came up with a better algorithm with regards to maximising the overlaps of lefespans between adjacent IDs in the dataset. In this visualisation, I have ordered the IDs by the timestamp at which they first enter the portfolio, and then also by the timestamp that they exit the portfolio. This creates the left to right downwards diagonal trend that is so evident here. This visualisation also clearly illustrates the possibility for an ID to have a broken lifespan as shown in the spike of dark colour towards the top of the dataset. One would intuitively think that this ID should be sorted and placed slightly higher in the ordering, but upon closer examination, there is a single light blue dot towards the right of this spike, and hence the second sorting criteria of `IDend` places it correctly as is.

<p align="center">
<img src="https://i.imgur.com/aTg06rp.png" alt="SortedByFirstTimestamp">
</p>

**Sorting By IDend, IDstart:**

This sorting method is identical to the previous, except that the timestamp that the ID leaves the portfolio is considered in sorting firstly, and then the timestamp at which it entered. I do not think that either algorithm benefits over the other in general, but for this specific dataset, this variant does seem to produce ever so slightly improved clustering of ID lifespans.

<p align="center">
<img src="https://i.imgur.com/wJO0IiX.png" alt="SortedByLastTimestamp">
</p>

**Sorting By Overlap Ratio:**
**(Work in progress)**


<p align="center">
<img src="https://i.imgur.com/fLQtO8L.png" alt="SortedByOverlapRatio">
</p>

## Batching Algorithm

The last task to be carried out by `DataWorker.py` with regards to preparing the data before being passed into the network is to batch the data for each passthrough of the network. The algorithm I devised to do so is within the `generateBatch()` function. This function takes in three parameters - `IDpointer`, `TSpointer` and a boolean `isTraining`. The two pointers keep track of where in the dataset the current batch is to be taken from and are returned from the function to be used iteratively in the next batch. The boolean flag outlines whether or not the data for a given batch is to be taken from the training or testing sets.

The algorithm progresses as so:

* Depending on the `isTraining` flag, the available IDs and timstamps are set to be either the the IDs and timestamps ranges within the training or testing sets. 

* Next, a check is performed whether or not the current batch being made would overflow past the range of IDs in the dataset. If so, the batchsize is reduced such that it ends at the last ID available. If this overflow occurs, then a flag `IDsComplete` is set to true which will be used to instruct the next batch to loop back and return to the beginning of the dataset when the total span of timestamps for these final IDs has also been covered by batches.

* So as to minimise padding at the initial timestamps in a batch, the algorithm finds the earliest timestamp that exists for all IDs in the current batch. It is at this timestamp that the current batch begins at. Fro example, if the current batch of IDs all did not exists for timestamps 0 to 10, and then one of them exists at timestamp 11, then this batch would begin at ID 11.

* The next step of the algorithm was introduced when I realised the existence of broken lifespans. Originally, all batches were made to a specified `sequenceLength` which was equal to the width of my LSTM ([the number of unrollings in the LSTM](#unrolling-a-recurrent-neural-network)). Any IDs not existing within the window of this `sequenceLength` of timestamps would be [padded with zeros](#padding). As I initially presumed that all IDs existed for a single, continuous range, then all padding would occur either at the beginning of end of a sequence. Upon discovering that some IDs have broken lifespans, these sequences could then including padding at any point within the sequence, and would thus effect the predictions and error calculation of my network. This is because the time-series element of the dataset would be broken, and although padding and masking would allow the network to ignore these breaks in the IDs lifespan, the network would then see that the data provided for the timestamp at which the IDs lifespan breaks preceeds the timestamp at which the ID comes back into the portfolio, hence the acutal time-series would be effected. To eliminate this problem, a batch's sequnce length would be reduced to the timestamp immediately prior to which a broken ID's lifespan re-entered the portflio.

* The next step is to create the `inputs`, `labels`, and `lengths` arrays to be fed into the network. The `lengths` array, again, was added to the algorithm upon my realisation that broken lifespans exist. Its purpose is to simply record the acutal length of the sequences being fed into the network, disregarding the padded elements. `inputs` has the shape (`batchSize`, `Constants.sequenceLength`, `numfeatures`) as it is `batchSize` number of sequences of IDs, each containing a number of timestamps equal to the width of the graph (padded or unpadded), and each of these containing 108 features (padded or unpadded). `labels` has the same shape, except that the 3rd dimension is 1 as it conrresponds to the single y-value paired with the input features. `lengths` is a 1-dimensional array of length `batchSize` as it contains a single number equating to the actual length, without padding, of the corresponding sequence.

* The algorithm then iterates over the next `batchSize` IDs and for each iterates over the next `sequenceLength` timestamps. If this timestamp for this ID contains features in `inputMatrix`, then these features are added to the input array. If not, then this element is padded with an array of 108 features and the length up to this point is added to `lengths`. The equivalent is done for the labels of the dataset, where a single 0 is added to the `labels` array if that ID for that timestamps does not exist.

* Upon populating these three arrays, a couple of checks need to be made within the function before returning the data to be fed into the network. Firstly, TSPointer is incremented by `Constants.sequenceLength` to set it at the beginning point for the next batch. A flag `TSsComplete` is set to true if none of the IDs currently being batched have any timestamps exsiting for the following batch. If this is true, then the next batch will be taken from the next `batchSize` IDs, and if not, it will be taken from the next timestamps of these same IDs. As well as this, if the next batch will be taken from a different set of IDs, then [the state of the LSTM will need to be reset](#resettin-the-state). Finally, if both `IDsComplete` and `TSsComplete` are true, then the end of the dataset has been reached and hence the end of an epoch.

## Padding

Because the width of my network, and hence the length of sequences being passed into it, is fixed and each batch spans over a fixed range of timestamps, any of these IDs which do not exist for any of these timestamps must have these missing timestamps padded with zeros. This means that if, for example, an ID exists over 115 timestamps (it has values for the 108 features for each of these 115 timestamps) and my network took in sequences of length 25, then this ID could be used in 4 batches were its features are passed in for all 25 timestamps in each, and then one final batch where its features for the 15 remaining timestamps are passed as the first 15 time steps into the network, and the remaining 10 are then padded with arrays of 108 zeros, thus allowing for the input of shape (25, 108) per ID in the batch.

I later realsied that there exists IDs in the dataset that do not only span a single, continuous range of timestamps, but instead it is possible for IDs to enter and exit the portfolio at any timestamp, more than once - although this is quite rare. In other words, a sequence of length 25 could have data for the first 10 timestamps, no data for the next 5, and data for the last 10, so there would be a gap of no data in the middle of the sequence. Because the data is a time-series and hence the input and label data at each timestamp are influenced by the preceeding timestamps, padding with zeros in the middle of a sequence would cause problems when making predictions and calculating their errors. I overcame this problem by altering my [batching algorithm](#batching-algorithm).

## Masking

Masking is a technique used to exclude any padded zeros added to input or label seuqences when making predictions and calculating the error and accuracy of these predictions.

If the recurrent neural network takes in inputs of fixed size _m_ [0..(_m - 1_)], but an input sequence of length _n < m_ is being passed through the network, then elements _n_ to _m - 1_ of the input and label sequences are padded with zeros. When this sequence is processed through the network, all matrix multiplications of the zero elements equate to zero, which is desired, but when a bias may be added to the output of a layer, this output may no longer be 0. This will then correspond to a prediction not equal to 0, thus creating an error due to the difference from the label 0 zero. This error effects the calculation of accuracy of the seuqences predictions, and even more crucially effects the backpropagation calculations, thus these padded zeros can influence the adjustments to the network's parameters when they should have no influence.

To eliminate the influence of these padded zeros, the vector of _m_ predictions made by the network for a corresponding input sequence of length _n_ is multiplied by a mask vector _M<sup>T</sup>_. This vector consists of 1 in the leftmost _n - 1_ elements and 0 in the rest, thus all predicted values at elements _n_ to _m - 1_ are set to 0 and so an error of 0 is calculated against the labels padded with zeros for all elements after. Therefore, no error is calculated for these padded values and so they have no influence in [backpropagation](#backpropagation).


**TO DO**
- Raw matrices
- Batching Algo (before & after broken lifespans)
- Sorting and batching with broken lifespans
- Binning/discretisation attempts
- Distribution of labels
- Theory
    - Neural Networks
    - Backpropagation
    - RNNs
    - Unrolling a Recurrent Neural Network
    - LSTMs
    - TensorFlow
- Model
    - Script then OOP
    - Initialising the graph
    - Optimiser
    - Activation functions
    - Loss functions
    - Accuracy calculation
    - Multi-layer
    - Passing and resetting state between batches
    - Masking
    - Dropout
- Evaluation
    - Overfitting the mean
