#!/bin/bash

layers=('self'
        'top' 
        'last')

b1=(0.9 0.85 0.99)
b2=(0.999 0.99) 



for layer in ${layers[@]}; do
    for i in ${b1[@]}; do
        for j in ${b2[@]}; do
            echo ${layer} ${i} ${j}
            python main.py --beta 0.01 --encoder 'both' --layer $layer --dataset 'imagenet' --b1 $i --b2 $j
        done
    done
done
