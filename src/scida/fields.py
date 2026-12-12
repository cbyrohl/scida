"""

"""

from __future__ import annotations

import inspect
import logging
from collections.abc import MutableMapping
from dataclasses import dataclass
from enum import Enum
from numbers import Real

import dask.array as da
import dask.dataframe as dd
import pint

from scida.helpers_misc import get_kwargs, sprint

log = logging.getLogger(__name__)


def _attach_units(field, units):
    """Keep identity unit scales from forcing full Dask chunk reads on slicing."""
    quantity = field * units
    if (
        isinstance(field, da.Array)
        and field.dtype.kind in "iuf"
        and isinstance(units, (pint.Quantity, pint.Unit))
        and quantity.dtype == field.dtype
    ):
        scale = getattr(units, "magnitude", 1)
        if isinstance(scale, Real) and scale == 1:
            return type(quantity)(field, quantity.units)
    return quantity


class FieldType(Enum):
    """
    Enum for field types.
    """

    INTERNAL = 1  # for internal use only
    IO = 2  # from disk
    DERIVED = 3  # derived from other fields


class FieldRecipe(object):
    """
    Recipe for a field.
    """

    def __init__(
        self, name, func=None, arr=None, description="", units=None, ftype=FieldType.IO
    ):
        """
        Recipes for a field. Either specify a function or an array.

        Parameters
        ----------
        name: str
            Name of the field.
        func: callable | None
            Function to construct array of the field.
        arr: da.Array | None
            Array to construct the field.
        description: str
            Description of the field.
        units: pint.Unit | str | None
            Units of the field.
        ftype: FieldType
            Type of the field.
        """
        if func is None and arr is None:
            raise ValueError("Need to specify either func or arr.")
        self.type = ftype
        self.name = name
        self.description = description
        self.units = units
        self.func = func
        self.arr = arr


class DerivedFieldRecipe(FieldRecipe):
    """
    Recipe for a derived field.
    """

    def __init__(self, name, func, description="", units=None):
        """See FieldRecipe for parameters."""
        super().__init__(
            name,
            func=func,
            description=description,
            units=units,
            ftype=FieldType.DERIVED,
        )


@dataclass
class _ScaledField:
    """A raw recipe result and the full lazy quantity shared by copies and merges."""

    raw: da.Array
    units: pint.Quantity
    full: pint.Quantity | None = None

    def resolve(self, rows):
        if self.full is None:
            if rows is not None:
                return _attach_units(self.raw[rows], self.units)
            # Once exposed, edits through any container must be visible to all.
            self.full = _attach_units(self.raw, self.units)
        return self.full if rows is None else self.full[rows]


@dataclass(frozen=True)
class _FieldSelection:
    """A particle selection shared by the deferred fields of one container."""

    source: FieldContainer
    rows: slice | None

    def resolve(self, key):
        return self.source._getitem(key, rows=self.rows)


class FieldContainer(MutableMapping):
    """A mutable collection of fields. Attempt to construct from derived fields recipes
    if needed."""

    def __init__(
        self,
        *args,
        fieldrecipes_kwargs=None,
        containers=None,
        aliases=None,
        withunits=False,
        ureg=None,
        parent: FieldContainer | None = None,
        name: str | None = None,
        **kwargs,
    ):
        """
        Construct a FieldContainer.

        Parameters
        ----------
        args
        fieldrecipes_kwargs: dict
            default kwargs used for field recipes
        containers: list[FieldContainer, str]
            list of containers to add. FieldContainers in the list will be deep copied.
            If a list element is a string, a new FieldContainer with the given name will be created.
        aliases
        withunits
        ureg
        parent: FieldContainer | None
            parent container
        kwargs
        """
        if aliases is None:
            aliases = {}
        if fieldrecipes_kwargs is None:
            fieldrecipes_kwargs = {}
        self.aliases = aliases
        self.name = name
        self._fields: dict[str, da.Array | _FieldSelection | _ScaledField] = {}
        self._fields.update(*args, **kwargs)
        self._fieldrecipes: dict[str, FieldRecipe] = {}
        self._fieldlength = None
        self.fieldrecipes_kwargs = fieldrecipes_kwargs
        self.withunits = withunits
        self._ureg: pint.UnitRegistry | None = ureg
        self._containers: dict[str, FieldContainer] = (
            dict()
        )  # other containers as subgroups
        if containers is not None:
            for k in containers:
                self.add_container(k, deep=True)
        self.internals = ["uid"]  # names of internal fields/groups
        self.parent = parent

    def set_ureg(self, ureg=None, discover=True):
        """
        Set the unit registry.

        Parameters
        ----------
        ureg: pint.UnitRegistry
            Unit registry.
        discover: bool
            Attempt to discover unit registry from fields.

        Returns
        -------

        """
        if ureg is None and not discover:
            raise ValueError("Need to specify ureg or set discover=True.")
        if ureg is None and discover:
            keys = self.keys(withgroups=False, withrecipes=False, withinternal=True)
            for k in keys:
                if hasattr(self[k], "units"):
                    if isinstance(self[k].units, pint.Unit):
                        ureg = self[k].units._REGISTRY
        self._ureg = ureg

    def get_ureg(self, discover=True):
        """
        Get the unit registry.

        Returns
        -------

        """
        if self._ureg is None and discover:
            self.set_ureg(discover=True)
        return self._ureg

    def copy_skeleton(self) -> FieldContainer:
        """
        Copy the skeleton of the container (i.e., only the containers, not the fields).

        Returns
        -------
        FieldContainer
        """
        res = FieldContainer()
        for k, cntr in self._containers.items():
            res[k] = cntr.copy_skeleton()
        return res

    def select_rows(self, rows: slice | None) -> FieldContainer:
        """Defer source field lookup and row slicing until a field is requested."""
        selected = FieldContainer()
        selection = _FieldSelection(self, rows)
        selected._fields.update(dict.fromkeys(self.keys(withgroups=False), selection))
        selected._containers.update(self._containers)
        return selected

    def _get_field(self, key, rows=None):
        field = self._fields[key]
        if isinstance(field, _FieldSelection):
            field = field.resolve(key)
            self._fields[key] = field
        if isinstance(field, _ScaledField):
            return field.resolve(rows)
        return field if rows is None else field[rows]

    def info(self, level=0, name: str | None = None) -> str:
        """
        Return a string representation of the object.

        Parameters
        ----------
        level: int
            Level in case of nested containers.
        name:
            Name of the container.

        Returns
        -------
        str
        """
        rep = ""
        length = self.fieldlength
        count = self.fieldcount
        if name is None:
            name = self.name
        ncontainers = len(self._containers)
        statstrs = []
        if length is not None and length > 0:
            statstrs.append("fields: %i" % count)
            statstrs.append("entries: %i" % length)
        if ncontainers > 0:
            statstrs.append("containers: %i" % ncontainers)
        if len(statstrs) > 0:
            statstr = ", ".join(statstrs)
            rep += sprint((level + 1) * "+", name, "(%s)" % statstr)
        for k in sorted(self._containers.keys()):
            v = self._containers[k]
            rep += v.info(level=level + 1)
        return rep

    def merge(self, collection: FieldContainer, overwrite: bool = True):
        """
        Merge fields, recipes and nested groups into this container.

        Groups present on both sides are merged recursively. New groups get
        independent container mappings. Field values and recipes are shared
        without evaluation. Existing groups keep their recipe settings and
        aliases, except when an incoming entry overwrites an alias by name.

        Parameters
        ----------
        collection: FieldContainer
            Container to merge.
        overwrite: bool
            Use the incoming entry on a name collision. If false, keep the
            existing entry. An evaluated field and its recipe count as one entry.

        Raises
        ------
        ValueError
            If the receiver is a descendant of the source.
        """
        if not isinstance(collection, FieldContainer):
            raise TypeError("Can only merge FieldContainers.")
        if self is collection:
            return
        # add_container(deep=False) allows the two trees to share subgroups.
        source_nodes = set()
        pending = [collection]
        while pending:
            node = pending.pop()
            if id(node) not in source_nodes:
                source_nodes.add(id(node))
                pending.extend(node._containers.values())
        if id(self) in source_nodes:
            raise ValueError("Cannot merge a container into its own descendant.")
        self._merge(collection, overwrite, source_nodes)

    def _merge(
        self, collection: FieldContainer, overwrite: bool, source_nodes: set[int]
    ):
        """Merge into receiver-owned nodes, detaching shared groups before edits."""
        existing = set(self.keys(withinternal=True)) | self.aliases.keys()
        for name in collection.keys(withinternal=True):
            group = collection._containers.get(name)
            if (
                group is not None
                and name in self._containers
                and name not in self.aliases
            ):
                target = self._containers[name]
                if target is group:
                    continue
                if id(target) in source_nodes:
                    self.add_container(target, deep=True, name=name)
                self._containers[name]._merge(group, overwrite, source_nodes)
                continue
            if not overwrite and name in existing:
                continue

            if name in self.aliases:
                self.aliases = self.aliases.copy()
                del self.aliases[name]
            self._containers.pop(name, None)
            self._fields.pop(name, None)
            self._fieldrecipes.pop(name, None)
            if group is not None:
                self.add_container(group, deep=True, name=name)
            else:
                if name in collection._fields:
                    self._fields[name] = collection._fields[name]
                if name in collection._fieldrecipes:
                    self._fieldrecipes[name] = collection._fieldrecipes[name]
        self._fieldlength = None

    @property
    def fieldcount(self):
        """
        Return the number of fields.

        Returns
        -------
        int
        """
        rcps = set(self._fieldrecipes)
        flds = set([k for k in self._fields if k not in self.internals])
        ntot = len(rcps | flds)
        return ntot

    @property
    def fieldlength(self):
        """
        Try to infer the number of entries for the fields in this container.
        If all fields have the same length, return this length. Otherwise, return None.

        Returns
        -------
        Optional[int]
        """
        if self._fieldlength is not None:
            return self._fieldlength
        if not self._fields:
            # can we infer from recipes?
            if len(self._fieldrecipes) > 0:
                # get first recipe
                name = next(iter(self._fieldrecipes.keys()))
                first = self._getitem(name, evaluate_recipe=True)
            else:
                return None
        else:
            first = self._get_field(next(iter(self._fields)))
        if all(first.shape[0] == self._get_field(k).shape[0] for k in self._fields):
            self._fieldlength = first.shape[0]
            return self._fieldlength
        else:
            return None

    def keys(
        self,
        withgroups: bool = True,
        withrecipes: bool = True,
        withinternal: bool = False,
        withfields: bool = True,
    ):
        """
        Return a list of keys in the container.

        Parameters
        ----------
        withgroups: bool
            Include sub-containers.
        withrecipes: bool
            Include recipes (i.e. not yet instantiated fields).
        withinternal: bool
            Include internal fields.
        withfields: bool
            Include fields.

        Returns
        -------

        """
        fieldkeys = []
        recipekeys: list[str] = []
        if withfields:
            fieldkeys = list(self._fields.keys())
            if not withinternal:
                for ikey in self.internals:
                    if ikey in fieldkeys:
                        fieldkeys.remove(ikey)
        if withrecipes:
            recipekeys = self._fieldrecipes.keys()
        fieldkeys = list(set(fieldkeys) | set(recipekeys))
        if withgroups:
            groupkeys = self._containers.keys()
            fieldkeys = list(set(fieldkeys) | set(groupkeys))
        return sorted(fieldkeys)

    def items(self, withrecipes=True, withfields=True, evaluate=True):
        """
        Return a list of tuples for keys/values in the container.

        Parameters
        ----------
        withrecipes: bool
            Whether to include recipes.
        withfields: bool
            Whether to include fields.
        evaluate: bool
            Whether to evaluate recipes.

        Returns
        -------
        list

        """
        return (
            (k, self._getitem(k, evaluate_recipe=evaluate))
            for k in self.keys(withrecipes=withrecipes, withfields=withfields)
        )

    def values(self, evaluate=True):
        """
        Return fields/recipes the container.

        Parameters
        ----------
        evaluate: bool
            Whether to evaluate recipes.

        Returns
        -------
        list

        """
        return (self._getitem(k, evaluate_recipe=evaluate) for k in self.keys())

    def register_field(
        self,
        containernames=None,
        name: str | None = None,
        description="",
        units=None,
    ):
        """
        Decorator to register a field recipe.

        Parameters
        ----------
        containernames: str | list[str] | None
            Name of the sub-container(s) to register to, or "all" for all, or None for self.
        name: str | None
            Name of the field. If None, the function name is used.
        description: str
            Description of the field.
        units: pint.Unit | str | None
            Units of the field.

        Returns
        -------
        callable

        """
        # we only construct field upon first call to it (default)
        # if to_containers, we register to the respective children containers
        containers = []
        if isinstance(containernames, list):
            containers = [self._containers[c] for c in containernames]
        elif containernames == "all":
            containers = self._containers.values()
        elif containernames is None:
            containers = [self]
        elif isinstance(containernames, str):  # just a single container as a string?
            containers.append(self._containers[containernames])
        else:
            raise ValueError("Unknown type.")

        def decorator(func, name=name, description=description, units=units):
            """
            Decorator to register a field recipe.
            """
            if name is None:
                name = func.__name__
            for container in containers:
                drvfields = container._fieldrecipes
                drvfields[name] = DerivedFieldRecipe(
                    name, func, description=description, units=units
                )
            return func

        return decorator

    def __setitem__(self, key, value):
        if key in self.aliases:
            key = self.aliases[key]
        if isinstance(value, FieldContainer):
            self._containers[key] = value
        elif isinstance(value, DerivedFieldRecipe):
            self._fieldrecipes[key] = value
        else:
            self._fields[key] = value

    def __getitem__(self, key):
        return self._getitem(key)

    def __iter__(self):
        return iter(self.keys())

    def __repr__(self) -> str:
        """
        Return a string representation of the object.
        Returns
        -------
        str
        """
        txt = ""
        txt += "FieldContainer[containers=%s, fields=%s]" % (
            len(self._containers),
            self.fieldcount,
        )
        return txt

    @property
    def dataframe(self):
        """
        Return a dask dataframe of the fields in this container.

        Returns
        -------
        dd.DataFrame

        """
        return self.get_dataframe()

    def get_dataframe(self, fields=None):
        """
        Return a dask dataframe of the fields in this container.

        Parameters
        ----------
        fields: list[str] | None
            List of fields to include. If None, include all. Selecting a vector
            expands its components into numbered columns such as `Position0`.
            An exact field name takes precedence over a component selector.

        Returns
        -------
        dd.DataFrame

        Raises
        ------
        ValueError
            If different fields or vector components produce the same column name.
        """
        columns = {}

        def add_column(name, source, values):
            if name in columns:
                previous, _ = columns[name]
                if previous != source:
                    raise ValueError(
                        f"DataFrame column {name!r} is produced by both "
                        f"{previous} and {source}."
                    )
            columns[name] = (source, values)

        if fields is None:
            fields = self.keys()
        for k in fields:
            idim = None
            if k not in self.keys():
                # could still be an index two 2D dataset
                i = -1
                while k[i:].isnumeric():
                    i += -1
                i += 1
                if i == 0:
                    raise ValueError("Field '%s' not found" % k)
                idim = int(k[i:])
                k = k.split(k[i:])[0]
            v = self[k]
            assert v.ndim <= 2  # cannot support more than 2 here...
            if idim is not None:
                if v.ndim <= 1:
                    raise ValueError("No second dimensional index for %s" % k)
                if idim >= v.shape[1]:
                    raise ValueError(
                        "Second dimensional index %i not defined for %s" % (idim, k)
                    )

            if v.ndim > 1:
                components = range(v.shape[1]) if idim is None else (idim,)
                for i in components:
                    add_column(f"{k}{i}", f"component {i} of field {k!r}", v[:, i])
            else:
                add_column(k, f"field {k!r}", v)
        dfs = []
        for k, (_, v) in columns.items():
            if isinstance(v, pint.Quantity):
                # pint quantities not supported yet in dd, so remove for now
                v = v.magnitude
            dfs.append(dd.from_dask_array(v, columns=[k]))
        ddf = dd.concat(dfs, axis=1)
        return ddf

    def add_alias(self, alias, name):
        """
        Add an alias for a field.

        Parameters
        ----------
        alias: str
            Alias name
        name: str
            Field name

        Returns
        -------
        None

        """
        self.aliases[alias] = name

    def remove_container(self, key):
        """
        Remove a sub-container.

        Parameters
        ----------
        key: str
            Name of the sub-container.

        Returns
        -------
        None
        """
        if key in self._containers:
            del self._containers[key]
        else:
            raise KeyError("Unknown container '%s'" % key)

    def add_container(self, key, deep=False, **kwargs):
        """
        Add a sub-container.

        Parameters
        ----------
        key: str, FieldContainer
        deep: bool
            If True, make a deep copy of the container.
        kwargs: dict
            keyword arguments for the FieldContainer constructor.

        Returns
        -------
        None
        """
        if isinstance(key, str):
            # create a new container with given name
            tkwargs = dict(**kwargs)
            if "name" not in tkwargs:
                tkwargs["name"] = key
            self._containers[key] = FieldContainer(
                fieldrecipes_kwargs=self.fieldrecipes_kwargs,
                withunits=self.withunits,
                ureg=self.get_ureg(),
                parent=self,
                **tkwargs,
            )
        elif isinstance(key, FieldContainer):
            # now we do a shallow or deep copy
            name = kwargs.pop("name", key.name)
            if deep:
                child = key.copy()
                child.parent = self
                self._containers[name] = child
            else:
                self._containers[name] = key
        else:
            raise ValueError("Unknown type.")

    def copy(self):
        """
        Copy the container tree, sharing field values and recipe definitions.

        Returns
        -------
        FieldContainer
        """
        instance = self.__class__()
        instance.name = self.name
        instance._fields = self._fields.copy()
        instance._fieldrecipes = self._fieldrecipes.copy()
        instance.aliases = self.aliases.copy()
        instance.fieldrecipes_kwargs = self.fieldrecipes_kwargs.copy()
        instance.withunits = self.withunits
        instance._ureg = self._ureg
        instance.internals = self.internals.copy()
        instance.parent = self.parent
        for k, v in self._containers.items():
            instance.add_container(v, deep=True, name=k)

        return instance

    def _getitem(
        self,
        key,
        force_derived=False,
        update_dict=True,
        evaluate_recipe=True,
        rows=None,
    ):
        """
        Get an item from the container.

        Parameters
        ----------
        key: str
        force_derived: bool
            Use the derived field description over instantiated fields.
        update_dict: bool
            Update the dictionary of instantiated fields.
        evaluate_recipe: bool
            Evaluate the recipe.
        rows: slice | None
            Select these rows after evaluating the recipe on the full source.

        Returns
        -------
        da.Array

        """
        if key in self.aliases:
            key = self.aliases[key]
        if key in self._containers:
            return self._containers[key]
        if key in self._fields and not force_derived:
            return self._get_field(key, rows)
        if key not in self._fieldrecipes:
            raise KeyError("Unknown field '%s'" % key)
        if not evaluate_recipe:
            return self._fieldrecipes[key]
        if not update_dict:
            field = self._instantiate_field(key)
            return field if rows is None else field[rows]
        self._fields[key] = self._instantiate_field(key, defer_scale=rows is not None)
        return self._get_field(key, rows)

    def _instantiate_field(self, key, defer_scale=False):
        """
        Instantiate a field from a recipe, i.e. create its dask array.

        Parameters
        ----------
        key: str
            Name of the field.
        defer_scale: bool
            Keep scalar unit scaling separate for row selections.

        Returns
        -------
        da.Array or _ScaledField
        """
        func = self._fieldrecipes[key].func
        units = self._fieldrecipes[key].units
        accept_kwargs = inspect.getfullargspec(func).varkw is not None
        func_kwargs = get_kwargs(func)
        dkwargs = self.fieldrecipes_kwargs
        ureg = None
        if "ureg" not in dkwargs or dkwargs["ureg"] is None:
            ureg = self.get_ureg()
            dkwargs["ureg"] = ureg
        # first, we overwrite all optional arguments with class instance defaults where func kwarg is None
        kwargs = {
            k: dkwargs[k]
            for k in (
                set(dkwargs) & set([k for k, v in func_kwargs.items() if v is None])
            )
        }
        # next, we add all optional arguments if func is accepting **kwargs and varname not yet in signature
        if accept_kwargs:
            kwargs.update(
                **{
                    k: v
                    for k, v in dkwargs.items()
                    if k not in inspect.getfullargspec(func).args
                }
            )
        # finally, instantiate field
        field = func(self, **kwargs)
        if self.withunits and units is not None:
            if not hasattr(field, "units"):
                # Multiplying first stops Dask pushing the slice into the read.
                # Cache the full raw result so other halos share the same recipe.
                if (
                    defer_scale
                    and isinstance(field, da.Array)
                    and field.dtype.kind in "iuf"
                    and isinstance(units, pint.Quantity)
                    and isinstance(units.magnitude, Real)
                    and units.magnitude != 1
                ):
                    return _ScaledField(field, units)
                field = _attach_units(field, units)
            else:
                has_reg1 = hasattr(field.units, "_REGISTRY")
                has_reg2 = hasattr(units, "_REGISTRY")
                has_regs = has_reg1 and has_reg2
                if has_regs:
                    if field.units._REGISTRY == units._REGISTRY:
                        if field.units != units:
                            # if unit is present, but unit from metadata is unknown,
                            # we stick with the former
                            if not (
                                hasattr(units, "units")
                                and str(units.units) == "unknown"
                            ):
                                try:
                                    field = field.to(units)
                                except pint.errors.DimensionalityError as e:
                                    raise ValueError(
                                        "Field '%s' units '%s' do not match '%s'"
                                        % (key, field.units, units)
                                    ) from e
                    else:
                        # this should not happen. TODO: figure out when this happens
                        log.warning(
                            "Unit registries of field '%s' do not match. container registry."
                            % key
                        )
        return field

    def __delitem__(self, key):
        if key in self._containers:
            del self._containers[key]
        elif key in self._fields:
            del self._fields[key]
        elif key not in self._fieldrecipes:
            raise KeyError("Unknown key '%s'" % key)
        self._fieldrecipes.pop(key, None)

    def __len__(self):
        return len(self.keys())

    def get(self, key, value=None, allow_derived=True, force_derived=False):
        """
        Get a field.

        Parameters
        ----------
        key: str
        value: da.Array
        allow_derived: bool
            Allow derived fields.
        force_derived: bool
            Use the derived field description over instantiated fields.

        Returns
        -------
        da.Array
        """
        if key in self._fieldrecipes and not allow_derived:
            raise KeyError("Field '%s' is derived (allow_derived=False)" % key)
        else:
            try:
                return self._getitem(
                    key, force_derived=force_derived, update_dict=False
                )
            except KeyError:
                return value


def walk_container(
    cntr, path="", handler_field=None, handler_group=None, withrecipes=False
):
    """
    Recursively walk a container and call handlers on fields and groups.

    Parameters
    ----------
    cntr: FieldContainer
        Container to walk.
    path: str
        relative path in hierarchy to this container
    handler_field: callable
        Function to call on fields.
    handler_group: callable
        Function to call on subcontainers.
    withrecipes: bool
        Include recipes.

    Returns
    -------
    None
    """
    keykwargs = dict(withgroups=True, withrecipes=withrecipes)
    for ck in cntr.keys(**keykwargs):
        # we do not want to instantiate entry from recipe by calling cntr[ck] here
        entry = cntr[ck]
        newpath = path + "/" + ck
        if isinstance(entry, FieldContainer):
            if handler_group is not None:
                handler_group(entry, newpath)
            walk_container(
                entry,
                newpath,
                handler_field,
                handler_group,
                withrecipes=withrecipes,
            )
        else:
            if handler_field is not None:
                handler_field(entry, newpath, parent=cntr)
