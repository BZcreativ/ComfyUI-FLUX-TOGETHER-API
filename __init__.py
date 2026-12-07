if __package__:
    from .nodes.api_node import HAS_COMFY_V3

    if HAS_COMFY_V3:
        from .nodes.api_node import comfy_entrypoint

        __all__ = ["comfy_entrypoint"]
    else:
        from .nodes.api_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

        __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
