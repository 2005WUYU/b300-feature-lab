"""Internal components for the B300 profile fitter."""

# The entry point also runs directly, with fitters/ on sys.path.
if __package__ == "_b300":
    import profile_schema_py as schema
else:
    from .. import profile_schema_py as schema
