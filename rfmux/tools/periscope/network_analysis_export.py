"""Save network analyses, adjust cable delay, and launch multisweeps."""

from __future__ import annotations
from pathlib import Path
from typing import Tuple, Optional

from .utils import *
from .dialogs import MultisweepDialog
from ...tuning import store


class NetworkAnalysisExportMixin:
    """Saving, cable-delay adjustment, and multisweep launch actions for a panel.

    The host panel supplies measurement containers and traces, resonance
    searches, plots, cable-length controls, and the session module.
    """

    #
    # 1. Saving
    #

    def save_netanal(self) -> Optional[Path]:
        """Save the network-analysis container through ``store`` and return its path.

        Subsequent saves update the same file using its recorded metadata.
        """
        if not self.netanal_container:
            return None
        path = store.save(self.netanal_container, "netanal",
                          label=self.current_params.get("label"))
        self._update_plot_titles()
        return path

    def _save_netanal_action(self) -> None:
        """Save the measurement and show its path, or a dialog if saving fails."""
        try:
            path = self.save_netanal()
        except Exception as e:
            traceback.print_exc()
            QtWidgets.QMessageBox.critical(
                self, "Save Error", f"Could not save this network analysis:\n{e}")
            return
        print(f"[Netanal] Saved {path}" if path
              else "[Netanal] Nothing measured yet, so nothing to save.")

    def _unwrap_cable_delay_action(self) -> None:
        """Fit cable delay, update phase plots, and display the fitted cable length."""
        # Get the active module
        active_module = self._get_active_module()
        if active_module is None:
            return

        trace = self._sweep_for_cable_delay(active_module)
        if trace is None:
            return
        freqs_active = trace['frequencies']
        phases_displayed_active_deg = np.degrees(np.angle(trace['iq_counts']))

        # Calculate new cable length
        L_old_physical, L_new_physical = self._calculate_cable_length(active_module, freqs_active, phases_displayed_active_deg)
        if L_new_physical is None:
            return
            
        # Update phase plots
        self._update_phase_plots(active_module, L_old_physical, L_new_physical)
        
        # Update cable length values
        self.module_cable_lengths[active_module] = L_new_physical
        self.cable_length_spin.blockSignals(True)
        self.cable_length_spin.setValue(L_new_physical)
        self.cable_length_spin.blockSignals(False)

    def _get_active_module(self) -> Optional[int]:
        """Return the panel's module number."""
        return self.module

    def _sweep_for_cable_delay(self, active_module: int) -> Optional[dict]:
        """Return the module's measurement data for cable-delay fitting."""
        trace = self.netanal_traces.get(active_module)
        if trace is None:
            QtWidgets.QMessageBox.information(
                self, "No Data", f"No data for Module {active_module}.")
        return trace

    def _calculate_cable_length(
        self, 
        active_module: int, 
        freqs_active: np.ndarray, 
        phases_displayed_active_deg: np.ndarray
    ) -> Tuple[float, Optional[float]]:
        """
        Calculate a new cable length based on phase data.
        
        Args:
            active_module: The module identifier
            freqs_active: Array of frequencies
            phases_displayed_active_deg: Array of phase values in degrees
            
        Returns:
            Tuple of (old_length, new_length) or (old_length, None) if calculation fails
        """
        if len(freqs_active) == 0:
            QtWidgets.QMessageBox.information(
                self, 
                "No Data", 
                "Selected sweep has no frequency data."
            )
            return 0.0, None
            
        L_old_physical = self.current_params.get('cable_length', DEFAULT_CABLE_LENGTH)
        
        try:
            tau_additional = fit_cable_delay(freqs_active, phases_displayed_active_deg)
            L_new_physical = calculate_new_cable_length(L_old_physical, tau_additional)

            # The firmware accepts 0-100 m. A short loopback fits to a few mm
            # either side of zero, so clamp quietly; a clamp of more than
            # 0.1 m (~0.5 ns) means the firmware's latency model is off.
            L_clamped = min(max(L_new_physical, 0.0), 100.0)
            if abs(L_clamped - L_new_physical) > 0.1:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Cable Length Out of Range",
                    f"Fitted cable length {L_new_physical:.3f} m is outside the "
                    f"firmware's 0-100 m range; using {L_clamped:.3f} m. The "
                    f"remaining phase slope is not a cable delay."
                )
            return L_old_physical, L_clamped
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, 
                "Calc Error", 
                f"Cable delay calc error: {str(e)}"
            )
            traceback.print_exc()
            return L_old_physical, None

    def _update_phase_plots(self, active_module: int, L_old_physical: float, L_new_physical: float) -> None:
        """
        Update phase plots with the new cable length.
        
        Args:
            active_module: The module identifier
            L_old_physical: The old cable length in meters
            L_new_physical: The new cable length in meters
        """
        if active_module not in self.plots:
            return

        plot_info = self.plots[active_module]
        trace = self.netanal_traces.get(active_module)

        if trace is not None and len(trace['frequencies']) > 0:
            freqs = trace['frequencies']
            phases = recalculate_displayed_phase(
                freqs, np.degrees(np.angle(trace['iq_counts'])),
                L_old_physical, L_new_physical,
            )
            if len(phases) > 0:
                phases = phases - phases[0]
            plot_info['phase_curve'].setData(freqs, ((phases + 180) % 360) - 180)

        plot_info['phase_plot'].enableAutoRange(pg.ViewBox.YAxis, True)

    def _on_cable_length_changed(self, new_length: float) -> None:
        """
        Handle changes to the cable length spinner.
        
        Args:
            new_length: The new cable length value in meters
        """
        if self.module is None:
            return
        self.module_cable_lengths[self.module] = new_length
        self._update_multisweep_button_state(self.module)

    #
    # 3. Module Tab and UI Management Methods
    #

    def _update_multisweep_button_state(self, module_id: Optional[int] = None) -> None:
        """
        Enable or disable the Take Multisweep button based on found resonances for the given module.
        
        Args:
            module_id: The module identifier or None to use the currently active module
        """
        if not hasattr(self, 'take_multisweep_btn'):
            return
        if module_id is None:
            module_id = self.module

        search = self.resonance_searches.get(module_id)
        self.take_multisweep_btn.setEnabled(
            bool(search and search.candidates) and not self.is_foreign_module)

    #
    # 4. Multisweep Dialog Management
    #

    def _show_multisweep_dialog(self) -> None:
        """Configure a multisweep using a catalog of the accepted resonances.

        The measurement is launched if the dialog is accepted.
        """
        # Get active module
        active_module = self._get_active_module()
        if active_module is None:
            return
            
        # A multisweep measures a ResonatorCatalog, so the search's accepted
        # candidates are named here, at the amplitude the netanal probed them
        # at. The catalog is not a file of its own: multisweep records the one
        # it swept in its own output, and the netanal holds the search it came
        # from. The frequency list the dialog shows is read back off it.
        search = self.resonance_searches.get(active_module)
        amplitude = self.netanal_traces.get(active_module, {}).get('sweep_amplitude')
        if not (search and search.candidates) or amplitude is None:
            self._show_status(
                f"Module {active_module}: run Find Resonances first.", ok=False)
            return
        catalog = search.to_catalog(module=active_module, amplitude=float(amplitude))
        
        # Walk up parent hierarchy to find Periscope instance
        # (panel may be wrapped in QDockWidget, so parent() might not be Periscope directly)
        periscope_parent = find_parent_with_attr(self, 'dac_scales')
        
        # Get DAC scales from the Periscope instance
        dac_scales_for_dialog = {}
        if periscope_parent and hasattr(periscope_parent, 'dac_scales'):
            dac_scales_for_dialog = periscope_parent.dac_scales
        elif hasattr(self, 'dac_scales'):
            dac_scales_for_dialog = self.dac_scales
        
        # Create and show the dialog
        dialog = MultisweepDialog(
            parent=self,
            catalog=catalog,
            dac_scales=dac_scales_for_dialog,
        )
        
        # Process dialog result
        if dialog.exec():
            params = dialog.get_parameters()
            if not params:
                return

            # Find Periscope parent (walk up hierarchy if needed)
            parent = find_parent_with_attr(self, '_start_multisweep_analysis')
            
            if parent:
                try:
                    parent._start_multisweep_analysis(params)
                except Exception as e:
                    error_msg = f"Error starting multisweep: {type(e).__name__}: {str(e)}"
                    print(error_msg, file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
                    QtWidgets.QMessageBox.critical(self, "Multisweep Error", error_msg)
            else:
                error_msg = "Cannot start multisweep: Parent integration missing (could not find Periscope parent)"
                print(f"ERROR: {error_msg}", file=sys.stderr)
                traceback.print_stack(file=sys.stderr)
                QtWidgets.QMessageBox.critical(self, "Error", error_msg)
