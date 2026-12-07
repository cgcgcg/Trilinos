// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONCOMMHELPER_DEF_HPP_
#define MUELU_MISAGGREGATIONCOMMHELPER_DEF_HPP_

#include <algorithm>

#include <Xpetra_Import.hpp>
#include <Xpetra_ImportFactory.hpp>
#include <Xpetra_Map.hpp>
#include <Xpetra_Vector.hpp>
#include <Xpetra_VectorFactory.hpp>

#include "MueLu_MISAggregationCommHelper_decl.hpp"

#include "MueLu_Aggregates.hpp"
#include "MueLu_Exceptions.hpp"
#include "MueLu_LWGraph.hpp"

namespace MueLu {

namespace MISAggregationDetail {

// Copy the owned part of data into a vector on the unique map, import to the overlapping map
// and copy the ghost part back.
template <class T, class LO, class GO, class NO>
void UpdateGhostsImpl(const Teuchos::ArrayRCP<T>& data,
                      const Teuchos::RCP<const Xpetra::Map<LO, GO, NO>>& uniqueMap,
                      const Teuchos::RCP<const Xpetra::Map<LO, GO, NO>>& overlapMap,
                      const Teuchos::RCP<const Xpetra::Import<LO, GO, NO>>& importer,
                      LO numOwned, LO numOverlap) {
  using vector_type  = Xpetra::Vector<T, LO, GO, NO>;
  using factory_type = Xpetra::VectorFactory<T, LO, GO, NO>;

  TEUCHOS_TEST_FOR_EXCEPTION(data.size() < numOverlap, Exceptions::RuntimeError,
                             "MISAggregationCommHelper::UpdateGhosts: array is too short.");

  Teuchos::RCP<vector_type> uniqueVec  = factory_type::Build(uniqueMap, false);
  Teuchos::RCP<vector_type> overlapVec = factory_type::Build(overlapMap, false);
  {
    Teuchos::ArrayRCP<T> uniqueData = uniqueVec->getDataNonConst(0);
    for (LO i = 0; i < numOwned; i++)
      uniqueData[i] = data[i];
  }
  overlapVec->doImport(*uniqueVec, *importer, Xpetra::INSERT);
  {
    Teuchos::ArrayRCP<const T> overlapData = overlapVec->getData(0);
    for (LO i = numOwned; i < numOverlap; i++)
      data[i] = overlapData[i];
  }
}

}  // namespace MISAggregationDetail

template <class LocalOrdinal, class GlobalOrdinal, class Node>
MISAggregationCommHelper<LocalOrdinal, GlobalOrdinal, Node>::MISAggregationCommHelper(const LWGraph& graph) {
  comm_       = graph.GetComm();
  uniqueMap_  = graph.GetDomainMap();
  overlapMap_ = graph.GetImportMap();
  numOwned_   = graph.GetNodeNumVertices();
  numOverlap_ = overlapMap_->getLocalNumElements();

  // The aggregation phases rely on the owned vertices coming first in the overlapping map.
  TEUCHOS_TEST_FOR_EXCEPTION(Teuchos::as<LO>(uniqueMap_->getLocalNumElements()) != numOwned_, Exceptions::RuntimeError,
                             "MISAggregationCommHelper: domain map of the graph does not match the number of local vertices.");
  for (LO i = 0; i < numOwned_; i++)
    TEUCHOS_TEST_FOR_EXCEPTION(uniqueMap_->getGlobalElement(i) != overlapMap_->getGlobalElement(i), Exceptions::RuntimeError,
                               "MISAggregationCommHelper: owned vertices must be listed first in the import map of the graph.");

  importer_ = ImportFactory::Build(uniqueMap_, overlapMap_);

  // The export lists of the importer tell us which of our vertices are ghosts on which ranks.
  // These correspond to the send lists in ML.
  ArrayView<const LO> exportLIDs  = importer_->getExportLIDs();
  ArrayView<const int> exportPIDs = importer_->getExportPIDs();

  ghostedOnPtr_.resize(numOwned_ + 1, 0);
  for (LO k = 0; k < exportLIDs.size(); k++)
    ghostedOnPtr_[exportLIDs[k] + 1]++;
  for (LO i = 0; i < numOwned_; i++)
    ghostedOnPtr_[i + 1] += ghostedOnPtr_[i];

  ghostedOnRanks_.resize(exportLIDs.size());
  Array<LO> fill(ghostedOnPtr_.begin(), ghostedOnPtr_.end() - 1);
  for (LO k = 0; k < exportLIDs.size(); k++)
    ghostedOnRanks_[fill[exportLIDs[k]]++] = exportPIDs[k];
  for (LO i = 0; i < numOwned_; i++)
    std::sort(ghostedOnRanks_.begin() + ghostedOnPtr_[i], ghostedOnRanks_.begin() + ghostedOnPtr_[i + 1]);

  ownerRank_ = ArrayRCP<LO>(numOverlap_, comm_->getRank());
  UpdateGhosts(ownerRank_);
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationCommHelper<LocalOrdinal, GlobalOrdinal, Node>::UpdateGhosts(const ArrayRCP<LO>& data) const {
  MISAggregationDetail::UpdateGhostsImpl<LO, LO, GO, NO>(data, uniqueMap_, overlapMap_, importer_, numOwned_, numOverlap_);
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationCommHelper<LocalOrdinal, GlobalOrdinal, Node>::UpdateGhosts(const ArrayRCP<GO>& data) const {
  MISAggregationDetail::UpdateGhostsImpl<GO, LO, GO, NO>(data, uniqueMap_, overlapMap_, importer_, numOwned_, numOverlap_);
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationCommHelper<LocalOrdinal, GlobalOrdinal, Node>::GatherFromGhosts(const ArrayRCP<const LO>& ghostContrib, Xpetra::CombineMode mode, ArrayRCP<LO>& ownedResult) const {
  TEUCHOS_TEST_FOR_EXCEPTION(ghostContrib.size() < numOverlap_ || ownedResult.size() < numOwned_, Exceptions::RuntimeError,
                             "MISAggregationCommHelper::GatherFromGhosts: array is too short.");

  RCP<LOVector> overlapVec = LOVectorFactory::Build(overlapMap_, true);
  RCP<LOVector> uniqueVec  = LOVectorFactory::Build(uniqueMap_, true);
  {
    // Owned entries stay zero, so they do not contribute regardless of how the combine mode treats them.
    ArrayRCP<LO> overlapData = overlapVec->getDataNonConst(0);
    for (LO i = numOwned_; i < numOverlap_; i++)
      overlapData[i] = ghostContrib[i];
  }
  // reverse mode of the importer: overlapping map -> unique map
  uniqueVec->doExport(*overlapVec, *importer_, mode);
  {
    ArrayRCP<const LO> uniqueData = uniqueVec->getData(0);
    for (LO i = 0; i < numOwned_; i++)
      ownedResult[i] = uniqueData[i];
  }
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationCommHelper<LocalOrdinal, GlobalOrdinal, Node>::UpdateAggregateGhosts(Aggregates& aggregates) const {
  UpdateGhosts(aggregates.GetVertex2AggId()->getDataNonConst(0));
  UpdateGhosts(aggregates.GetProcWinner()->getDataNonConst(0));
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
bool MISAggregationCommHelper<LocalOrdinal, GlobalOrdinal, Node>::IsGhostedOn(LO lid, int rank) const {
  if (lid < 0 || lid >= numOwned_)
    return false;
  return std::binary_search(ghostedOnRanks_.begin() + ghostedOnPtr_[lid], ghostedOnRanks_.begin() + ghostedOnPtr_[lid + 1], rank);
}

}  // namespace MueLu

#endif /* MUELU_MISAGGREGATIONCOMMHELPER_DEF_HPP_ */
