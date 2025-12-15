## DynaGFN for TSP

Note that the dataset is already provided in the [`../data/tsp_nls`](../data/tsp_nls) directory.

### Training

The checkpoints will be saved in [`../pretrained/tsp_dyna`](../pretrained/tsp_dyna) (for DynaGFN) or [`../pretrained/tsp_nls`](../pretrained/tsp_nls) (for baseline GFACS).

#### Train DynaGFN model for TSP with `$N` nodes

```bash
python train_dyna.py $N
```

#### Train baseline GFACS model for TSP with `$N` nodes

```bash
python train.py $N
```

### Testing

Test DynaGFN for TSP with `$N` nodes:
```bash
python test_dyna.py $N -p "path_to_checkpoint"
```

Test baseline GFACS for TSP with `$N` nodes:
```bash
python test.py $N -p "path_to_checkpoint"
```

Test GFACS for TSPlib instances assigned to model trained with `$N` nodes:
```bash
python test_tsplib.py -p "path_to_checkpoint"
```

Note that we test the model with TSPlib instances assigned to the model trained with the similar number of nodes. For models trained with 200, 500, 1000 nodes, we test the model with TSPlib instances with 100-299, 300-699, 700-1499 nodes, respectively.
