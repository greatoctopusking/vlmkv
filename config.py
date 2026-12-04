#utils.image.py
cfg_img_size = 224

#model
cfg_patch_grid = 16     #16 * 16 grids
cfg_patch_size = cfg_img_size // cfg_patch_grid

cfg_vocab_size = 8192

cfg_encoder_dim = 192
cfg_encoder_heads = 4
cfg_encoder_layers = 4

cfg_decoder_dim = 256
cfg_decoder_heads = 8
cfg_decoder_layers = 6

cfg_scale = 0.02
cfg_seed = 42
cfg_max_new = 8