#!/bin/bash
# Creates pageviews.pkl for get_pageview. Based on the staff code in Assignment 1, part 3.
#
# Run: bash get_pageviews.sh <data folder>
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DATA_DIR=$(cd "$1" && pwd)

PV_PATH=https://dumps.wikimedia.org/other/pageview_complete/monthly/2021/2021-08/pageviews-202108-user.bz2
PV_NAME=pageviews-202108-user.bz2
PV_TEMP=pageviews-202108-user-4dedup.txt

mkdir -p ~/pageviews
cd ~/pageviews

# Download the file (2.3GB)
wget -N -nv $PV_PATH

# Filter for English pages, and keep just two fields: article id (3) and monthly
# total number of page views (5). Then remove lines that are not numbers.
bzcat $PV_NAME | grep "^en\.wikipedia" | cut -d' ' -f3,5 | grep -P "^\d+\s\d+$" > $PV_TEMP

python3 "$SCRIPT_DIR/build_pageviews.py" $PV_TEMP "$DATA_DIR"
