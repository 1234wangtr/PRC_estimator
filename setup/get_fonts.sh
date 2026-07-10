#!/bin/bash
set -e
# install Times New Roman and Droid Sans Fallback fonts. 
sudo apt update
sudo apt install ttf-mscorefonts-installer
sudo apt install fonts-droid-fallback
# clear old font cache and matplotlib cache
fc-cache -f -v
rm -rf ~/.cache/matplotlib