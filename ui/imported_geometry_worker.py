"""Background worker for imported VMF geometry findings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from core.imported_map import (
    ImportedMapGeometryAnalysisResult,
    ImportedMapGeometryFindings,
    ImportedSolidGeometryAnalysisConfig,
    build_imported_map_geometry_findings,
)
from source.vmf_import import (
    ImportedVMFSourceDocument,
    analyze_imported_map_geometry,
    read_imported_map_file_document,
)


@dataclass(frozen=True)
class ImportedMapGeometryAnalysisRequest:
    """Immutable input snapshot for one background analysis request."""

    vmf_path: Path
    config: ImportedSolidGeometryAnalysisConfig


@dataclass(frozen=True)
class ImportedMapGeometryWorkerResult:
    """Exact C5B/C6A results produced for one request."""

    request: ImportedMapGeometryAnalysisRequest
    source_document: ImportedVMFSourceDocument
    map_analysis: ImportedMapGeometryAnalysisResult
    findings: ImportedMapGeometryFindings


@dataclass(frozen=True)
class ImportedMapGeometryWorkerFailure:
    """Safe command-level failure returned for one request."""

    request: ImportedMapGeometryAnalysisRequest
    message: str


class ImportedMapGeometryWorker(QObject):
    """Run one imported-map reader/C5B/C6A pipeline in its QThread."""

    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(self, request: ImportedMapGeometryAnalysisRequest):
        super().__init__()
        self._request = request

    @property
    def request(self) -> ImportedMapGeometryAnalysisRequest:
        """Return the immutable request this worker owns."""

        return self._request

    @staticmethod
    def _error_message(error: BaseException) -> str:
        message = str(error).strip()
        return message or error.__class__.__name__

    @Slot()
    def run(self) -> None:
        """Execute exactly reader → C5B → C6A, then always finish."""

        try:
            try:
                file_document = read_imported_map_file_document(self._request.vmf_path)
            except FileNotFoundError:
                self.failed.emit(
                    ImportedMapGeometryWorkerFailure(
                        request=self._request,
                        message=(
                            "Unable to read VMF: input file does not exist: "
                            f"{self._request.vmf_path}"
                        ),
                    )
                )
                return
            except IsADirectoryError:
                self.failed.emit(
                    ImportedMapGeometryWorkerFailure(
                        request=self._request,
                        message=(
                            "Unable to read VMF: selected path is not a file: "
                            f"{self._request.vmf_path}"
                        ),
                    )
                )
                return
            except OSError as error:
                self.failed.emit(
                    ImportedMapGeometryWorkerFailure(
                        request=self._request,
                        message=f"Unable to read VMF: {self._error_message(error)}",
                    )
                )
                return
            except Exception as error:
                self.failed.emit(
                    ImportedMapGeometryWorkerFailure(
                        request=self._request,
                        message=f"Unable to read VMF: {self._error_message(error)}",
                    )
                )
                return

            imported_scene = file_document.imported_scene
            if imported_scene is None:
                detail = (
                    file_document.diagnostics[0].message
                    if file_document.diagnostics
                    else "the importer did not produce an ImportedMapScene"
                )
                self.failed.emit(
                    ImportedMapGeometryWorkerFailure(
                        request=self._request,
                        message=f"Unable to read VMF: {detail}",
                    )
                )
                return

            try:
                map_analysis = analyze_imported_map_geometry(
                    imported_scene,
                    config=self._request.config,
                )
                findings = build_imported_map_geometry_findings(map_analysis)
                if map_analysis.imported_scene is not imported_scene:
                    raise ValueError(
                        "map analysis did not retain the imported scene from the file document"
                    )
                if findings.source_map_analysis is not map_analysis:
                    raise ValueError(
                        "findings did not retain the exact map analysis result"
                    )
            except Exception as error:
                self.failed.emit(
                    ImportedMapGeometryWorkerFailure(
                        request=self._request,
                        message=f"Geometry analysis failed: {self._error_message(error)}",
                    )
                )
                return

            self.succeeded.emit(
                ImportedMapGeometryWorkerResult(
                    request=self._request,
                    source_document=file_document.source_document,
                    map_analysis=map_analysis,
                    findings=findings,
                )
            )
        except Exception as error:
            # Keep an unexpected worker-boundary failure visible to the GUI
            # without allowing it to disappear or terminate the application.
            self.failed.emit(
                ImportedMapGeometryWorkerFailure(
                    request=self._request,
                    message=f"Geometry analysis failed: {self._error_message(error)}",
                )
            )
        finally:
            self.finished.emit()


__all__ = [
    "ImportedMapGeometryAnalysisRequest",
    "ImportedMapGeometryWorker",
    "ImportedMapGeometryWorkerFailure",
    "ImportedMapGeometryWorkerResult",
]
