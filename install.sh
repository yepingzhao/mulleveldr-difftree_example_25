conda create --name dmt python=3.10 
conda activate dmt
# conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia  
pip install torch torchvision

pip install lightning
pip install plotly   
pip install scipy
pip install kornia   
pip install scikit-learn 
pip install matplotlib   
pip install pynndescent  
pip install scanpy   
pip install wandb
pip install -U 'jsonargparse[signatures]>=4.27.7'
pip install munkres
pip install -U kaleido
pip install pacmap
pip install anytree
pip3 install igraph
pip3 install leidenalg
pip install --user scikit-misc
pip install cospar
pip3 install -U xformers


wget https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
sudo apt install ./google-chrome-stable_current_amd64.deb