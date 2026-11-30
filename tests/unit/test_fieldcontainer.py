import dask.array as da
import numpy as np
import pytest

from scida.fields import FieldContainer


@pytest.mark.unit
class TestFieldContainerBasics:
    def test_empty_container(self):
        fc = FieldContainer()
        assert len(fc) == 0
        assert fc.fieldcount == 0
        assert fc.fieldlength is None
        assert list(fc.keys()) == []

    def test_set_and_get_field(self):
        fc = FieldContainer()
        arr = da.ones(10)
        fc["field1"] = arr
        assert "field1" in fc.keys()
        assert da.allclose(fc["field1"], arr)

    def test_fieldcount_excludes_internals(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc["uid"] = da.arange(10)  # uid is internal by default
        assert fc.fieldcount == 1

    def test_fieldcount_includes_recipes(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc.register_field(name="derived")(lambda container: da.zeros(10))
        assert fc.fieldcount == 2

    def test_fieldlength(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc["field2"] = da.ones(10)
        assert fc.fieldlength == 10

    def test_delitem_field(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        assert "field1" in fc.keys()
        del fc["field1"]
        assert "field1" not in fc.keys()

    @pytest.mark.parametrize("materialized", [False, True], ids=["lazy", "cached"])
    def test_delitem_recipe(self, materialized):
        fc = FieldContainer()
        calls = []

        @fc.register_field()
        def mass(container):
            calls.append("mass")
            return da.from_array(np.arange(3))

        if materialized:
            np.testing.assert_array_equal(fc["mass"].compute(), np.arange(3))
        del fc["mass"]

        assert calls == (["mass"] if materialized else [])
        assert "mass" not in fc.keys()
        with pytest.raises(KeyError):
            fc["mass"]

    def test_delitem_unknown_raises(self):
        fc = FieldContainer()
        with pytest.raises(KeyError):
            del fc["nonexistent"]

    def test_getitem_unknown_raises(self):
        fc = FieldContainer()
        with pytest.raises(KeyError):
            fc["nonexistent"]

    def test_repr(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        rep = repr(fc)
        assert "FieldContainer" in rep
        assert "fields=1" in rep

    def test_len(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(5)
        fc["field2"] = da.ones(5)
        assert len(fc) == 2


@pytest.mark.unit
class TestFieldContainerKeys:
    def test_keys_withgroups(self):
        fc = FieldContainer()
        fc.add_container("group1")
        fc["field1"] = da.ones(5)
        keys = fc.keys(withgroups=True)
        assert "group1" in keys
        assert "field1" in keys

    def test_keys_without_groups(self):
        fc = FieldContainer()
        fc.add_container("group1")
        fc["field1"] = da.ones(5)
        keys = fc.keys(withgroups=False)
        assert "group1" not in keys
        assert "field1" in keys

    def test_keys_without_recipes(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(5)
        fc.register_field(name="derived")(lambda container: da.zeros(5))
        keys_with = fc.keys(withrecipes=True)
        keys_without = fc.keys(withrecipes=False)
        assert "derived" in keys_with
        assert "derived" not in keys_without

    def test_keys_with_internal(self):
        fc = FieldContainer()
        fc["uid"] = da.arange(5)
        fc["field1"] = da.ones(5)
        keys_with = fc.keys(withinternal=True)
        keys_without = fc.keys(withinternal=False)
        assert "uid" in keys_with
        assert "uid" not in keys_without

    def test_keys_sorted(self):
        fc = FieldContainer()
        fc["zebra"] = da.ones(5)
        fc["alpha"] = da.ones(5)
        keys = fc.keys()
        assert keys == sorted(keys)


@pytest.mark.unit
class TestFieldContainerCopy:
    def test_copy_preserves_named_hierarchy_in_one_traversal(self, monkeypatch):
        source = FieldContainer(name="root")
        source.add_container("snapshot")
        source["snapshot"].add_container("gas")
        source["snapshot"]["gas"].add_container("metals")
        root_copy = FieldContainer.copy
        visits = []

        def counted_copy(container, *args, **kwargs):
            visits.append(container)
            return root_copy(container, *args, **kwargs)

        monkeypatch.setattr(FieldContainer, "copy", counted_copy)
        copied = source.copy()
        assert len(visits) <= 4
        assert copied.name == source.name
        original = source
        for name in ["snapshot", "gas", "metals"]:
            assert copied[name] is not original[name]
            assert copied[name].name == original[name].name == name
            assert copied[name].parent is copied
            assert original[name].parent is original
            copied, original = copied[name], original[name]

    def test_copy_fields(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc2 = fc.copy()
        assert "field1" in fc2.keys()
        assert da.allclose(fc2["field1"], da.ones(10))

    def test_copy_independent(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc2 = fc.copy()
        fc2["field2"] = da.zeros(10)
        assert "field2" not in fc.keys()

    def test_copy_preserves_aliases(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc.add_alias("alias1", "field1")
        fc2 = fc.copy()
        assert "alias1" in fc2.aliases

    def test_copy_skeleton(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc.add_container("group1")
        fc["group1"]["inner_field"] = da.ones(5)
        skeleton = fc.copy_skeleton()
        assert "group1" in skeleton._containers
        assert "field1" not in skeleton._fields
        assert "inner_field" not in skeleton["group1"]._fields


@pytest.mark.unit
class TestFieldContainerContainers:
    def test_add_container_by_name(self):
        fc = FieldContainer()
        fc.add_container("group1")
        assert "group1" in fc._containers
        assert isinstance(fc["group1"], FieldContainer)

    def test_add_container_by_instance(self):
        fc = FieldContainer()
        child = FieldContainer(name="child")
        child["field1"] = da.ones(5)
        fc.add_container(child, deep=True)
        assert "child" in fc._containers
        assert "field1" in fc["child"].keys()

    def test_remove_container(self):
        fc = FieldContainer()
        fc.add_container("group1")
        fc.remove_container("group1")
        assert "group1" not in fc._containers

    def test_remove_container_unknown_raises(self):
        fc = FieldContainer()
        with pytest.raises(KeyError):
            fc.remove_container("nonexistent")

    def test_set_container(self):
        fc = FieldContainer()
        child = FieldContainer(name="child")
        fc["child"] = child
        assert "child" in fc._containers
        assert isinstance(fc["child"], FieldContainer)

    def test_nested_access(self):
        fc = FieldContainer()
        fc.add_container("group1")
        fc["group1"]["field1"] = da.ones(5)
        assert da.allclose(fc["group1"]["field1"], da.ones(5))

    def test_constructor_containers_list(self):
        fc = FieldContainer(containers=["group1", "group2"])
        assert "group1" in fc._containers
        assert "group2" in fc._containers


@pytest.mark.unit
class TestFieldContainerMerge:
    def test_merge_detaches_a_shared_group_before_editing_it(self):
        source = FieldContainer(containers=["gas", "stars"])
        source["gas"]["temperature"] = da.ones(3)
        dest = FieldContainer()
        dest.add_container(source["stars"], name="gas")

        dest.merge(source, overwrite=False)

        assert dest["gas"]["temperature"] is source["gas"]["temperature"]
        assert dest["gas"].parent is dest
        assert source["stars"].keys() == []
        assert source["stars"].parent is source

    def test_merge_into_source_descendant(self):
        root = FieldContainer(containers=["child"])
        with pytest.raises(ValueError, match="descendant"):
            root["child"].merge(root)
        assert root["child"].keys() == []

    @pytest.mark.parametrize("overwrite", [False, True])
    def test_recursive_merge_respects_precedence_and_keeps_source(self, overwrite):
        destination = FieldContainer()
        source = FieldContainer()
        for root, value, unique_name in [
            (destination, 10, "existing"),
            (source, 20, "incoming"),
        ]:
            root.add_container("group")
            root["group"].add_container("nested")
            for group in [root, root["group"], root["group"]["nested"]]:
                group["conflict"] = da.from_array([value])
                group[unique_name] = da.from_array([value + 1])

        destination.merge(source, overwrite=overwrite)
        for merged, original in [
            (destination, source),
            (destination["group"], source["group"]),
            (destination["group"]["nested"], source["group"]["nested"]),
        ]:
            assert merged["conflict"].compute().item() == (20 if overwrite else 10)
            assert merged["existing"].compute().item() == 11
            assert merged["incoming"].compute().item() == 21
            assert original["conflict"].compute().item() == 20
            assert original["incoming"].compute().item() == 21
            assert "existing" not in original

    def test_incoming_subtree_has_independent_containers_and_parents(self):
        source = FieldContainer()
        source.add_container("particles")
        source["particles"].add_container("gas")
        source["particles"]["gas"]["mass"] = da.ones(3)
        source["particles"]["gas"].add_alias("m", "mass")

        destination = FieldContainer()
        destination.merge(source)
        particles = destination["particles"]
        gas = particles["gas"]
        assert particles.name == "particles" and gas.name == "gas"
        assert particles.parent is destination and gas.parent is particles
        assert source["particles"].parent is source
        assert source["particles"]["gas"].parent is source["particles"]
        gas["m"] = da.zeros(3)
        np.testing.assert_array_equal(gas["mass"].compute(), [0, 0, 0])
        np.testing.assert_array_equal(
            source["particles"]["gas"]["m"].compute(), [1, 1, 1]
        )

    @pytest.mark.parametrize("overwrite", [False, True])
    @pytest.mark.parametrize("source_is_group", [False, True])
    def test_group_and_field_compete_for_one_name(self, overwrite, source_is_group):
        left, right = FieldContainer(), FieldContainer()
        group_side, field_side = (right, left) if source_is_group else (left, right)
        group_side.add_container("gas")
        group_side["gas"]["mass"] = da.from_array([5])
        field_side["gas"] = da.from_array([7])

        left.merge(right, overwrite=overwrite)
        group_wins = source_is_group == overwrite
        if group_wins:
            assert left["gas"]["mass"].compute().item() == 5
            assert "gas" not in left.keys(withgroups=False)
        else:
            assert left["gas"].compute().item() == 7
            assert "gas" not in left.keys(withfields=False, withrecipes=False)

    @pytest.mark.parametrize("overwrite", [False, True])
    def test_alias_and_incoming_physical_field_precedence(self, overwrite):
        left, right = FieldContainer(), FieldContainer()
        left["mass"] = da.from_array([5])
        left.add_alias("m", "mass")
        right["m"] = da.from_array([7])

        left.merge(right, overwrite=overwrite)
        assert left["m"].compute().item() == (7 if overwrite else 5)
        assert left["mass"].compute().item() == 5
        assert right["m"].compute().item() == 7

    @pytest.mark.parametrize("overwrite", [False, True])
    @pytest.mark.parametrize(
        "left_kind,right_kind",
        [
            ("field", "lazy"),
            ("cached", "field"),
            ("cached", "lazy"),
            ("lazy", "cached"),
        ],
    )
    def test_recipe_conflicts(self, overwrite, left_kind, right_kind):
        left, right = FieldContainer(), FieldContainer()
        calls = []
        for group, kind, value in [(left, left_kind, 10), (right, right_kind, 20)]:
            if kind == "field":
                group["result"] = da.from_array([value])
            else:

                @group.register_field(name="result")
                def recipe(container, value=value):
                    calls.append(value)
                    return da.from_array([value])

                if kind == "cached":
                    assert group["result"].compute().item() == value

        calls_before_merge = list(calls)
        left.merge(right, overwrite=overwrite)
        assert calls == calls_before_merge
        winner = right_kind if overwrite else left_kind
        assert ("result" in left.keys(withfields=False)) == (winner != "field")
        assert ("result" in right.keys(withfields=False)) == (right_kind != "field")
        assert ("result" in right.keys(withrecipes=False)) == (right_kind != "lazy")
        assert left["result"].compute().item() == (20 if overwrite else 10)
        assert right["result"].compute().item() == 20

    @pytest.mark.parametrize("overwrite,expected", [(True, 3), (False, 2)])
    def test_fieldlength_after_merge(self, overwrite, expected):
        destination, source = FieldContainer(), FieldContainer()
        destination["mass"] = da.ones(2)
        source["mass"] = da.ones(3)
        assert destination.fieldlength == 2
        destination.merge(source, overwrite=overwrite)
        assert destination.fieldlength == expected
        assert source.fieldlength == 3

    def test_adding_a_different_length_field_invalidates_cached_length(self):
        left, right = FieldContainer(), FieldContainer()
        left["x"] = da.ones(2)
        right["y"] = da.ones(3)
        assert left.fieldlength == 2
        left.merge(right, overwrite=False)
        assert left.fieldlength is None

    def test_merge_root_fields(self):
        fc1 = FieldContainer()
        fc1["field1"] = da.ones(5)
        fc2 = FieldContainer()
        fc2["field2"] = da.zeros(5)
        fc1.merge(fc2)
        assert "field1" in fc1._fields
        assert "field2" in fc1._fields

    def test_merge_overwrite(self):
        fc1 = FieldContainer()
        fc1["field1"] = da.ones(5)
        fc2 = FieldContainer()
        fc2["field1"] = da.zeros(5)
        fc1.merge(fc2, overwrite=True)
        assert da.allclose(fc1["field1"], da.zeros(5))

    def test_merge_nested_containers(self):
        fc1 = FieldContainer()
        fc1.add_container("group1")
        fc1["group1"]["a"] = da.ones(5)

        fc2 = FieldContainer()
        fc2.add_container("group1")
        fc2["group1"]["b"] = da.zeros(5)

        fc1.merge(fc2)
        assert "a" in fc1["group1"]._fields
        assert "b" in fc1["group1"]._fields

    def test_merge_type_error(self):
        fc = FieldContainer()
        with pytest.raises(TypeError):
            fc.merge("not a container")


@pytest.mark.unit
class TestFieldContainerAliases:
    def test_alias_get(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc.add_alias("alias1", "field1")
        assert da.allclose(fc["alias1"], da.ones(10))

    def test_alias_set(self):
        fc = FieldContainer()
        fc["field1"] = da.ones(10)
        fc.add_alias("alias1", "field1")
        fc["alias1"] = da.zeros(10)
        assert da.allclose(fc["field1"], da.zeros(10))


@pytest.mark.unit
class TestFieldContainerInfo:
    def test_info_empty(self):
        fc = FieldContainer(name="root")
        info = fc.info()
        assert isinstance(info, str)

    def test_info_with_fields(self):
        fc = FieldContainer(name="root")
        fc["field1"] = da.ones(10)
        info = fc.info()
        assert "root" in info
        assert "fields: 1" in info

    def test_info_with_containers(self):
        fc = FieldContainer(name="root")
        fc.add_container("group1")
        fc["group1"]["field1"] = da.ones(5)
        info = fc.info()
        assert "group1" in info


@pytest.mark.unit
class TestFieldContainerDataFrame:
    @pytest.mark.parametrize("fields", [None, ["vel", "vel0"], ["vel0", "vel"]])
    def test_get_dataframe_rejects_ambiguous_columns(self, fields):
        container = FieldContainer()
        container["vel"] = da.from_array([[1, 2], [3, 4]])
        container["vel0"] = da.from_array([10, 20])
        with pytest.raises(ValueError, match="column 'vel0'") as conflict:
            if fields is None:
                _ = container.dataframe
            else:
                container.get_dataframe(fields)
        assert "component 0 of field 'vel'" in str(conflict.value)
        assert "field 'vel0'" in str(conflict.value)

    def test_get_dataframe_rejects_two_expanded_vector_components(self):
        container = FieldContainer()
        container["v"] = da.ones((2, 11))
        container["v1"] = da.zeros((2, 2))
        with pytest.raises(ValueError, match="column 'v10'") as conflict:
            container.get_dataframe()
        assert "component 10 of field 'v'" in str(conflict.value)
        assert "component 0 of field 'v1'" in str(conflict.value)

    @pytest.mark.parametrize(
        "fields,columns,expected",
        [
            (["vel0"], ["vel0"], [[10], [20]]),
            (["vel"], ["vel0", "vel1"], [[1, 2], [3, 4]]),
            (["vel1"], ["vel1"], [[2], [4]]),
            (["vel0", "vel0"], ["vel0"], [[10], [20]]),
            (["vel", "vel", "vel1"], ["vel0", "vel1"], [[1, 2], [3, 4]]),
            (["vel1", "vel", "vel1"], ["vel1", "vel0"], [[2, 1], [4, 3]]),
        ],
    )
    def test_get_dataframe_column_values_and_laziness(self, fields, columns, expected):
        from dask import delayed

        reads = []

        @delayed
        def read_array(name, values):
            reads.append(name)
            return np.array(values)

        container = FieldContainer()
        container["vel"] = da.from_delayed(
            read_array("vector", [[1, 2], [3, 4]]), shape=(2, 2), dtype=int
        )
        container["vel0"] = da.from_delayed(
            read_array("scalar", [10, 20]), shape=(2,), dtype=int
        )

        frame = container.get_dataframe(fields)
        assert list(frame.columns) == columns
        assert reads == []
        result = frame.compute(scheduler="synchronous")
        np.testing.assert_array_equal(result.to_numpy(), expected)
        assert set(reads) == {"scalar" if fields[0] == "vel0" else "vector"}

    def test_get_dataframe_1d(self):
        fc = FieldContainer()
        fc["x"] = da.arange(10)
        fc["y"] = da.ones(10)
        df = fc.get_dataframe()
        assert "x" in df.columns
        assert "y" in df.columns
        assert len(df) == 10

    def test_get_dataframe_2d(self):
        fc = FieldContainer()
        fc["coords"] = da.ones((10, 3))
        df = fc.get_dataframe()
        assert "coords0" in df.columns
        assert "coords1" in df.columns
        assert "coords2" in df.columns

    def test_get_dataframe_selected_fields(self):
        fc = FieldContainer()
        fc["x"] = da.arange(10)
        fc["y"] = da.ones(10)
        df = fc.get_dataframe(fields=["x"])
        assert "x" in df.columns
        assert "y" not in df.columns

    def test_get_dataframe_unknown_field_raises(self):
        fc = FieldContainer()
        fc["x"] = da.arange(10)
        with pytest.raises(ValueError):
            fc.get_dataframe(fields=["nonexistent"])
