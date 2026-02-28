import os
import matplotlib.pyplot as plt
import scanpy as sc
import torch
import lightning as pl
import wandb
import pandas as pd
import plotly.express as px
import plotly.subplots as sp


class VisualizationCallback(pl.Callback):
    def __init__(self, output_dir="output"):
        # adata = adata
        self.output_dir = output_dir
        self.upload_dict = False
        os.makedirs(output_dir, exist_ok=True)

    def get_our_visualization(self, trainer, pl_module, down_sample=10000):

        data_input = []
        data_list = []
        for batch in trainer.datamodule.val_dataloader():

            data_input_item = batch["data_input_item"].to(pl_module.device)
            index = batch["index"]

            x_masked, lat_high_dim, lat_vis, lat_vis_list = pl_module(
                data_input_item,
                tau=pl_module.hparams.tau,  # Access hyperparameters from the model
            )

            lat_vis_list_stack = torch.stack(lat_vis_list, dim=0)
            data_list.append(lat_vis_list_stack)
            data_input.append(data_input_item)

        # import pdb; pdb.set_trace()
        data = torch.cat(data_list, dim=1)
        data_input = torch.cat(data_input, dim=0)
        # data_p = data.permute(1, 0, 2, 3).reshape(lat_vis_list_stack.shape[0], -1, data.shape[-1])

        return data, data_input


    def plot_umap(self, adata, data_input):

        import umap

        umap_model = umap.UMAP(n_neighbors=15, n_components=2, metric="euclidean")
        umap_data = umap_model.fit_transform(data_input)

        umap_fig = px.scatter(
            x=umap_data[:, 0],
            y=umap_data[:, 1],
            color=adata.obs["final_annotation"],
            title="UMAP Projection of Latent Space",
            labels={"x": "UMAP 1", "y": "UMAP 2"},
        )
        return umap_fig


    def plot_single_plot(self, adata, info='batch', color_map=None):
        df = pd.DataFrame(
            {
                "x": adata.obsm["X_dmtevt"][:, 0],
                "y": adata.obsm["X_dmtevt"][:, 1],
                info: adata.obs[info],
            }
        )

        # 如果没有提供 color_map，就根据全部类别生成一个固定映射
        if color_map is None:
            categories = df[info].unique()
            px_colors = px.colors.qualitative.Set1  # 可换成其它调色板
            color_map = {cat: px_colors[i % len(px_colors)] for i, cat in enumerate(sorted(categories))}

        fig1 = px.scatter(
            df, x="x", y="y", color=info, title=info, opacity=0.6,
            color_discrete_map=color_map
        )
        fig1.update_traces(marker=dict(size=2))
        fig1.update_layout(height=500, width=1000, showlegend=True)
        return fig1

    def plot_dmt(self, adata, data_input, lat_vis, text='', info='batch'):

        down_sample = 10000
        if data_input.shape[0] > down_sample:
            indices_t = torch.randperm(data_input.shape[0])[
                :down_sample
            ]  # torch tensor [K]

            idx_np = indices_t.detach().cpu().numpy()

            # 切 data_input（torch 或 numpy 都兼容）
            if isinstance(data_input, torch.Tensor):
                data_input = data_input[indices_t]
                lat_vis = lat_vis[indices_t]
            else:
                data_input = data_input[idx_np]
                lat_vis = lat_vis[idx_np]

            # 切 adata：必须用 numpy 索引或布尔掩码
            adata = adata[idx_np, :].copy()

        adata.obsm["X_dmtevt"] = lat_vis.detach().cpu().numpy()

        fig_dict = {}
        fig = self.plot_single_plot(adata, info=info)
        fig_dict[f'{info}/batch_{text}'] = fig


        

        return fig_dict

    def on_validation_epoch_end(self, trainer, pl_module):

        # if in training and epoch == 0, return
        if trainer.state.fn == pl.pytorch.trainer.states.TrainerFn.FITTING and trainer.current_epoch == 0:

            return

        up_dict = {}
        adata = trainer.datamodule.adata

        sc.set_figure_params(dpi=100, facecolor="white", frameon=False)

        # if 'PCA' not in adata.uns and :
        #     sc.tl.pca(adata, n_comps=50)
        #     adata.uns['PCA'] = adata.obsm['X_pca']

        lat_vis, data_input = self.get_our_visualization(trainer, pl_module)
        # import pdb; pdb.set_trace()

        # info_list = ['batch', 'cell_type']
        info_list = trainer.datamodule.info_list
        for i in range(lat_vis.shape[0]):
            for info in info_list:
                fig_dict = self.plot_dmt(adata, data_input, lat_vis[i], text=f'_layer{i}', info=info)
                up_dict.update(fig_dict)

        # data_input = data_input.detach().cpu().numpy()
        # if self.upload_dict == False:
        #     umap_fig = self.plot_umap(adata, data_input)
        #     up_dict["umap_projection"] = umap_fig
        #     self.upload_dict = True

        trainer.logger.experiment.log(up_dict)
