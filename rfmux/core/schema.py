"""Base object for CRS objects.

To specialize a CRS object for a particular experiment, you're
encouraged to create a subclass.
"""

from sqlalchemy import Column, Integer, String, ForeignKey, UniqueConstraint, Float
from sqlalchemy.orm import relationship, backref
from sqlalchemy.orm.collections import attribute_mapped_collection

from . import hardware_map
from .hardware_map import Boolean, HWMResource, HWMQuery

import asyncio
import concurrent.futures
import contextlib
import sqlalchemy
import threading
import tuber


class ArgumentFiller:
    """Allow ORM structure to partially fill function-call arguments.

    The ORM gives you object-based handles to "ReadoutModule" and
    "ReadoutChannel objects like so:

        >>> mod = crs.module[3].channel[4]

    The ArgumentFiller allows these indexed objects to automatically be
    translated into function-call arguments on a TuberObject. For example:

        >>> crs.get_frequency(d.UNITS.HZ, channel=3, module=4)

    can be equivalently expressed as

        >>> crs.module[3].channel[4].get_frequency(d.UNITS.HZ)

    FIXME: it would be wonderful if tab-completion worked here, but it doesn't.
    """

    def __init__(self, getobject, **arg_mappers):
        self.getobject = getobject
        self.arg_mappers = arg_mappers

    def __call__(decorator, cls):

        def tuber_context(self):
            obj = decorator.getobject(self)
            kwargs = {n: f(self) for (n, f) in decorator.arg_mappers.items()}
            return tuber.client.Context(obj, **kwargs)

        cls.tuber_context = tuber_context

        def __getattr__(self, name):
            """This is a fall-through replacement for __getattr__.

            We assume we're capturing a function call that's missing
            arguments. We fill in these arguments and dispatch the call.

            See `TuberObject.__getattr__` for details.
            """

            # Refuse to __getattr__ a couple of special names used elsewhere.
            if tuber.client.attribute_blacklisted(name):
                raise AttributeError("'%s' is not a valid method or property!" % name)

            parent = decorator.getobject(self)

            # Raise an Attribute error if the parent board isn't set
            if parent is None:
                raise AttributeError("'%s' is not a valid method or property!" % name)
            m = getattr(parent, name)

            async def acall(*args, **kwargs):
                mapped_args = {n: f(self) for (n, f) in decorator.arg_mappers.items()}

                return await m(*args, **kwargs, **mapped_args)

            return acall

        cls.__getattr__ = __getattr__
        return cls


class Crate(hardware_map.HWMResource):
    __tablename__ = "crates"
    __table_args__ = (UniqueConstraint("serial"),)
    __mapper_args__ = {"polymorphic_identity": __package__}

    _pk = Column(Integer, primary_key=True)
    serial = Column(String, doc="The serial number written on the board (verbatim!)")

    slots = relationship(
        "CRS",
        lazy="dynamic",
        query_class=hardware_map.HWMQuery,
        doc="""A SQLAlchemy subquery corresponding to this Crate's
            CRS boards. If you want to index this array using slot index,
            you should use the 'crs' object instead.""",
        overlaps="slot",
    )

    slot = relationship(
        "CRS",
        # Joined, because a board's name includes its crate: a board that is
        # given to another thread cannot load it there
        backref=backref("crate", overlaps="slots", lazy="joined"),
        collection_class=attribute_mapped_collection("slot"),
        doc="The Crate's CRS boards, indexed as you would expect.",
    )

    def __repr__(self):
        return f"{self.__class__.__name__}({self.serial})"


class _Unresolved:
    """Something of a board's that is yet to be resolved.

    How it is used tells what it is. A method is called and awaited, and
    resolves its board as part of that: boards called in parallel resolve in
    parallel. A constant has its values read (crs.UNITS.VOLTS), which cannot
    be awaited, so that blocks.
    """

    def __init__(self, crs, name):
        self._crs = crs
        self._name = name

    def __repr__(self):
        return f"<{self._name} of {self._crs!r}, which is not resolved yet>"

    async def __call__(self, *args, **kwargs):
        await self._crs.resolve()
        return await getattr(self._crs, self._name)(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if not self._crs._tuber_resolved:
            self._crs._resolve_and_block()
        return getattr(getattr(self._crs, self._name), name)


class CRS(hardware_map.HWMResource, tuber.TuberObject):
    __tablename__ = "crs"
    __table_args__ = (UniqueConstraint("serial"),)
    __mapper_args__ = {"polymorphic_identity": "CRS", "polymorphic_on": "_cls"}

    _pk = Column(Integer, primary_key=True)
    _cls = Column(String, nullable=False)
    _crate_pk = Column(Integer, ForeignKey("crates._pk"), index=True)

    hostname = Column(String, doc="The hostname (or IP) to use for this resource.")
    serial = Column(String, doc="The serial number written on the board (verbatim!)")
    slot = Column(Integer, doc="The Crate slot occupied by this board")

    backplane_serial = Column(
        String, doc="The serial number of the Crate occupied by this board"
    )

    online = Column(Boolean, default=True)

    def __init__(self, *args, **kwargs):
        if "module" not in kwargs and "modules" not in kwargs:
            self.modules = [ReadoutModule(module=m + 1) for m in range(8)]

        hardware_map.HWMResource.__init__(self, *args, **kwargs)
        self.reconstruct()

    @sqlalchemy.orm.reconstructor
    def reconstruct(self):
        self._resolving = {}  # by event loop
        self._resolve_lock = threading.Lock()
        tuber.TuberObject.__init__(
            self, "Dfmux", hostname=self.tuber_hostname, convert_json=True
        )

    modules = relationship(
        "ReadoutModule",
        lazy="dynamic",
        query_class=HWMQuery,
        doc="This is a SQLAlchemy subquery; you probably want 'module'",
        overlaps="module",
    )

    module = relationship(
        "ReadoutModule",
        backref=backref("crs", overlaps="modules"),
        collection_class=attribute_mapped_collection("module"),
        doc="""Readout modules associated with this CRS board.

            You can use these modules to write more legible function calls.
            For example, the following two calls are equivalent::

                >>> x = d.get_fast_samples(100, d.UNITS.NORMALIZED, module=1)

                >>> mod = d.module[1]
                >>> mod.get_fast_samples(100, d.UNITS.NORMALIZED, module=1)

            When writing Python code that involves multiple operations in
            sequence to a single hardware element, the second form is often
            much clearer.""",
    )

    def __repr__(self):
        if self.crate:
            return f"{self.crate}.{self.__class__.__name__}(slot={self.slot})"
        else:
            return f"{self.__class__.__name__}({self.serial})"

    @property
    def tuber_hostname(self):
        """Hostname, derived from whatever the ORM tree knows about"""

        if self.hostname:
            # We have a hostname; just use it.
            return self.hostname

        if self.serial:
            # We have a serial number; compute the hostname.
            return f"rfmux{self.serial}.local"

        if self.slot and self.crate:
            # We have a slot and crate,
            # we can use the crate-based hostname (i.e. slot3.crate001.local).
            return f"slot{self.slot}.crate{self.crate.serial}.local"

        raise NameError(
            "Couldn't figure out a Tuber URI for this object! "
            "I need serial or crate information."
        )

    def __getattr__(self, name):
        # Private names are never the board's: SQLAlchemy and IPython probe
        # for them.
        if name.startswith("_") or self.__dict__.get("_tuber_resolved", True):
            return super().__getattr__(name)
        return _Unresolved(self, name)

    def __dir__(self):
        # Tab completion asks for this. Someone is waiting, so a board that is
        # slow to answer completes with its methods the next time.
        if not self.__dict__.get("_tuber_resolved", True):
            with contextlib.suppress(Exception):
                self._resolve_and_block(timeout=1)
        return super().__dir__()

    def _resolve_and_block(self, timeout=None):
        """Resolve from synchronous code. A timeout ends the wait, and leaves
        the board to resolve in the background."""
        done = concurrent.futures.Future()

        def run():
            try:
                done.set_result(asyncio.run(self.resolve()))
            except Exception as e:
                done.set_exception(e)

        # On another thread, as this one may be running an event loop
        threading.Thread(target=run, daemon=True, name="rfmux-resolve").start()
        done.result(timeout)

    def _resolve_meta(self, meta):
        # Threads may each have asked the board
        with self._resolve_lock:
            return super()._resolve_meta(meta)

    async def resolve(self):
        """Resolve the board now, rather than when it is first used.

        Calls that need it at the same time share one request, and its
        failure. The next call after a failure asks again.
        """
        if self._tuber_resolved:
            return
        loop = asyncio.get_running_loop()
        task = self._resolving.get(loop)
        if task is None:
            task = self._resolving[loop] = loop.create_task(self.tuber_resolve())
            task.add_done_callback(lambda _: self._resolving.pop(loop))
        # Shielded, for one caller's cancellation to leave the others be
        await asyncio.shield(task)


@ArgumentFiller(
    lambda m: m.crs,
    module=lambda m: m.module,
)
class ReadoutModule(HWMResource):
    """ReadoutModule provides a home for module-scope functions."""

    __tablename__ = "readout_modules"
    __mapper_args__ = {"polymorphic_identity": __package__, "polymorphic_on": "_cls"}

    def __init__(self, *args, **kwargs):
        # Every channel, unless told which: see _insert_channels
        self._all_channels = "channel" not in kwargs and "channels" not in kwargs
        super().__init__(*args, **kwargs)

    def __repr__(self):
        return "%s.%s(%r)" % (self.crs.__repr__(), self.__class__.__name__, self.module)

    def index(self):
        """
        A shorthand string representation for this readout module, in the form:
        'crs0030_rmod1'
        """

        return "crs%s_rmod%d" % (self.crs.serial, self.module)

    # Boilerplate
    _cls = Column(String, nullable=False)
    _pk = Column(Integer, primary_key=True)
    _crs_pk = Column(Integer, ForeignKey("crs._pk"), index=True)
    module = Column(Integer, index=True, doc="Module number (1-4)")

    channel = relationship(
        "ReadoutChannel",
        backref=backref("module", overlaps="channels"),
        collection_class=attribute_mapped_collection("channel"),
        doc="""Readout channels associated with this module.

            You can use these modules to write more legible function calls.
            For example, the following two calls are equivalent::

                >>> x = d.get_frequency(d.UNITS.HZ, d.TARGET.DEMOD,
                ...                        channel=1,
                ...                        module=1
                ...                        )

                >>> c = d.module[1].channel[1]
                >>> c.get_frequency(d.UNITS.HZ, d.TARGET.DEMOD)

            When writing Python code that involves multiple operations in
            sequence to a single hardware element, the second form is often
            much clearer.""",
    )

    channels = relationship(
        "ReadoutChannel",
        lazy="dynamic",
        query_class=HWMQuery,
        doc="This is a SQLAlchemy subquery; you probably want 'channel'",
        overlaps="channel",
    )


@ArgumentFiller(
    lambda c: c.crs,
    module=lambda c: c.module.module,
    channel=lambda c: c.channel,
)
class ReadoutChannel(HWMResource):
    """ReadoutChannel provides a home for channel-scope functions."""

    __tablename__ = "readout_channels"
    __mapper_args__ = {"polymorphic_identity": __package__, "polymorphic_on": "_cls"}

    def __repr__(self):
        return "%r.%s(%r)" % (self.module, self.__class__.__name__, self.channel)

    # Boilerplate
    _cls = Column(String, nullable=False)
    _pk = Column(Integer, primary_key=True)
    _mod_pk = Column(Integer, ForeignKey("readout_modules._pk"), index=True)

    channel = Column(Integer, index=True, doc="Channel number (1-1024)")

    frequency = Column(
        Float,
        doc="Frequency",
    )

    crs = property(
        lambda x: x.module.crs if x.module else None,
        doc="Shortcut back to the CRS board",
    )

    resonator = relationship(
        "Resonator",
        secondary="channel_mappings",
        primaryjoin="ReadoutChannel._pk == ChannelMapping._readout_channel_pk",
        secondaryjoin="ChannelMapping._resonator_pk == Resonator._pk",
        uselist=False,
        lazy="joined",
        doc="Shortcut through channelmapping to associated resonator obj.",
        overlaps="resonator,readout_channel",
    )


@sqlalchemy.event.listens_for(ReadoutModule, "after_insert", propagate=True)
def _insert_channels(mapper, connection, module):
    """Give a new module its channels.

    As rows, and not as ReadoutChannel objects: a board has 8192, and
    SQLAlchemy takes about 20 times as long to insert that many objects.
    """
    if module._all_channels:
        connection.execute(
            sqlalchemy.insert(ReadoutChannel.__table__),
            [{"_cls": ReadoutChannel.__mapper__.polymorphic_identity,
              "_mod_pk": module._pk,
              "channel": c + 1} for c in range(1024)],
        )


class Wafer(HWMResource):
    """Wafer keeps track of on-chip resonators, which have properties"""

    __tablename__ = "wafers"
    __mapper_args__ = {"polymorphic_identity": __package__, "polymorphic_on": "_cls"}

    # MR what are table_args?

    def __repr__(self):
        return "%s(%r)" % (self.__class__.__name__, self.name)

    _cls = Column(String, nullable=False)
    _pk = Column(Integer, primary_key=True)

    name = Column(String, nullable=False)  # eg DrkC

    resonator = relationship(
        "Resonator",
        backref=backref("wafer", overlaps="resonators"),
        collection_class=attribute_mapped_collection("name"),
        doc="""doc.""",
    )

    resonators = relationship(
        "Resonator",
        lazy="dynamic",
        query_class=HWMQuery,
        doc="This is a SQLAlchemy subquery; you probably want 'resonator'",
        overlaps="resonator",
    )


class Resonator(HWMResource):
    """Resonator keeps tabs on individual MKID resonators and their properties"""

    __tablename__ = "resonators"
    __mapper_args__ = {"polymorphic_identity": __package__, "polymorphic_on": "_cls"}

    def __repr__(self):
        return f"{self.wafer}.{self.__class__.__name__}({self.name})"

    _cls = Column(String, nullable=False)
    _pk = Column(Integer, primary_key=True)
    _mod_pk = Column(Integer, ForeignKey("wafers._pk"), index=True)

    name = Column(String, index=True)
    bias_freq = Column(Float, nullable=True)
    bias_amplitude = Column(Float, nullable=True)

    readout_channel = relationship(
        "ReadoutChannel",
        secondary="channel_mappings",
        primaryjoin="ChannelMapping._resonator_pk == Resonator._pk",
        secondaryjoin="ReadoutChannel._pk == ChannelMapping._readout_channel_pk",
        uselist=False,
        lazy="joined",
        overlaps="resonator,readout_channel",
    )


class ChannelMapping(HWMResource):
    """ChannelMappings associate ReadoutChannels with Resonators"""

    __tablename__ = "channel_mappings"
    __table_args__ = ()
    __mapper_args__ = {"polymorphic_identity": __package__, "polymorphic_on": "_cls"}

    # def __repr__(self):
    #     return "%s: ReadoutChannel: %r, Resonator: %r" % (self.__class__.__name__, self.readout_channel, self.resonator)

    _cls = Column(String)
    _pk = Column(Integer, primary_key=True)

    _readout_channel_pk = Column(
        Integer, ForeignKey("readout_channels._pk"), index=True
    )
    _resonator_pk = Column(Integer, ForeignKey("resonators._pk"), index=True)

    def __repr__(self):
        return f"""{self.__class__.__name__}:
            ReadoutChannel: {self.readout_channel}
            Resonator:      {self.resonator}"""

    readout_channel = relationship(
        "ReadoutChannel",
        backref=backref(
            "channel_map", uselist=False, overlaps="resonator,readout_channel"
        ),
    )

    resonator = relationship(
        "Resonator",
        backref=backref(
            "channel_map", uselist=False, overlaps="resonator,readout_channel"
        ),
    )

    crs = property(lambda x: x.readout_channel.crs if x.readout_channel else None)


# vim: sts=4 ts=4 sw=4 tw=78 smarttab expandtab
