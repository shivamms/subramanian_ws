#!/bin/bash
docker run -it --rm \
  --name subramanian_ws \
  --platform linux/amd64 \
  -p 5901:5901 \
  -v /Users/subbu/development/nculus_ws/subramanian_ws:/root/subramanian_ws \
  -v /Users/subbu/development/nculus_ws/docs:/root/docs \
  subramanian_ws:latest